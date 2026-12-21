"""Reuse Torq board allocations, with a local ADB pool for standalone runs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from torq.lab.boards import BoardsControl


class BoardControlError(RuntimeError):
    """Raised when the shared ADB board pool cannot be used."""


def resolve_board_control_file(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise BoardControlError(f"Torq bench control file not found: {path}")
        return path
    configured = os.getenv("TORQ_BOARDS_CONTROL", "").strip()
    if configured:
        path = Path(configured).expanduser().resolve()
    else:
        default = Path.home() / ".config" / "torq-control.json"
        path = default if default.exists() else Path(__file__).with_name("board_control.json")
    if path.exists() and not path.is_file():
        raise BoardControlError(f"Board control path is not a file: {path}")
    return path


def create_board_control(
    control_file: str | Path, *, address: str | None = None,
) -> AdbBoardControl | BoardsControl:
    path = Path(control_file)
    if not path.exists():
        return AdbBoardControl(path)
    try:
        with path.open(encoding="utf-8") as file_obj:
            AdbBoardControl._lock(file_obj)
            data = json.load(file_obj)
    except (OSError, ValueError) as exc:
        raise BoardControlError(f"Could not read board control file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BoardControlError(f"Invalid board control file {path}: expected an object")
    boards, locks = data.get("board_ips"), data.get("board_locks")
    if (
        not isinstance(boards, list) or not boards
        or not all(isinstance(board, str) and board.strip() for board in boards)
        or len(set(boards)) != len(boards)
        or not isinstance(locks, list) or len(boards) != len(locks)
        or not all(isinstance(locked, bool) for locked in locks)
    ):
        raise BoardControlError(f"Invalid board allocation in {path}: check board_ips/board_locks")
    if address is not None and address not in boards:
        raise BoardControlError(f"Requested board {address} is not in the board pool")
    backend = data.get("backend", "adb")
    if not isinstance(backend, str) or not backend.strip():
        raise BoardControlError(f"Invalid board backend in {path}")
    from torq.lab.boards import create_boards_control

    return create_boards_control(str(path), backend=backend)


class AdbBoardControl:
    def __init__(self, control_file: str | Path) -> None:
        self.control_file = Path(control_file)

    @staticmethod
    def _adb_prefix(device_id: str | None = None) -> list[str]:
        command = ["adb"]
        host = os.environ.get("ADB_SERVER_HOST")
        port = os.environ.get("ADB_SERVER_PORT")
        if host:
            command.extend(["-H", host])
        if port:
            command.extend(["-P", port])
        if device_id:
            command.extend(["-s", device_id])
        return command

    def _discover_devices(self) -> list[str]:
        try:
            result = subprocess.run(
                self._adb_prefix() + ["devices"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BoardControlError(f"Could not query ADB devices: {exc}") from exc
        if result.returncode:
            raise BoardControlError(
                f"ADB device query failed (exit {result.returncode}): {result.stderr}"
            )
        return [
            fields[0]
            for line in result.stdout.splitlines()[1:]
            if len(fields := line.split()) >= 2 and fields[1] == "device"
        ]

    @staticmethod
    def _lock(file_obj) -> None:
        try:
            import fcntl
        except ImportError as exc:
            raise BoardControlError(
                "Shared board allocation requires POSIX file locking"
            ) from exc
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_EX)

    @staticmethod
    def _read(file_obj) -> dict:
        file_obj.seek(0)
        raw = file_obj.read().strip()
        return json.loads(raw) if raw else {}

    @staticmethod
    def _write(file_obj, data: dict) -> None:
        file_obj.seek(0)
        file_obj.truncate()
        json.dump(data, file_obj)
        file_obj.flush()
        os.fsync(file_obj.fileno())

    def _acquire(self, address: str | None) -> tuple[str, str, None]:
        self.control_file.parent.mkdir(parents=True, exist_ok=True)
        while True:
            with self.control_file.open("a+", encoding="utf-8") as file_obj:
                self._lock(file_obj)
                data = self._read(file_obj)
                connected_devices = self._discover_devices()
                board_ids = data.get("board_ips")
                if board_ids is None:
                    board_ids = connected_devices
                    if not board_ids:
                        raise BoardControlError("No online ADB devices were found")
                    data = {
                        "backend": "adb",
                        "board_ips": board_ids,
                        "board_locks": [False] * len(board_ids),
                        "board_user": "",
                        "board_private_key_path": None,
                    }
                locks = data.get("board_locks")
                if not isinstance(board_ids, list) or not isinstance(locks, list):
                    raise BoardControlError("Invalid ADB board control file")
                if len(board_ids) != len(locks):
                    raise BoardControlError(
                        "ADB board control file has mismatched board and lock entries"
                    )

                connected = set(connected_devices)
                missing = [device for device in board_ids if device not in connected]
                if missing:
                    raise BoardControlError(
                        "Allocated ADB devices are no longer online: "
                        + ", ".join(missing)
                    )

                if address is not None:
                    if address not in board_ids:
                        raise BoardControlError(
                            f"Requested ADB device {address} is not in the board pool"
                        )
                    candidates = (board_ids.index(address),)
                else:
                    candidates = range(len(board_ids))
                for index in candidates:
                    if not locks[index]:
                        locks[index] = True
                        self._write(file_obj, data)
                        return "", board_ids[index], None

            print("All requested ADB boards are currently in use; waiting.")
            time.sleep(10)

    def _release(self, address: str) -> None:
        with self.control_file.open("a+", encoding="utf-8") as file_obj:
            self._lock(file_obj)
            data = self._read(file_obj)
            try:
                index = data["board_ips"].index(address)
            except (KeyError, ValueError) as exc:
                raise BoardControlError(
                    f"ADB device {address} is not in the board control file"
                ) from exc
            if not data["board_locks"][index]:
                raise BoardControlError(f"ADB device {address} is not locked")
            data["board_locks"][index] = False
            self._write(file_obj, data)

    @contextmanager
    def board(self, address: str | None = None) -> Iterator[tuple[str, str, None]]:
        user, device_id, private_key = self._acquire(address)
        try:
            yield user, device_id, private_key
        finally:
            self._release(device_id)
