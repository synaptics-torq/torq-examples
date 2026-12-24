"""DUT deploy + inference runner (host-driven reconstruction, step 2 matrix).

Deploys the host-prepared stack (step 1, host_converter.py) onto the DUT
board and runs the per-demo inference matrix:

    deploy (once per run):
      1. connectivity       remote reachability + DUT arch check
      2. prepare workspace  wipe DUT root, push examples source, rebuild venv
      3. push models        all selected demos' model dirs, host -> DUT
      4. ko swap            rmmod syna_npu -> push .ko -> insmod -> lsmod verify
      5. wheel install      push aarch64 torq-runtime wheel -> pip --force-reinstall
    infer (per demo):
      6. demo deps + inputs + per-demo inference commands
    profile (per demo):
      7. repo-root profile.py --repeat 3 over the demo's VMFBs (7 metrics)

The DUT workspace is wiped and rebuilt on every run: stale files on the
board (old models, old venv state, old sources) would pollute the test
results.

Inference commands are ported 1:1 from the legacy DUT-driven builder
(demo_executor._build_demo_run_commands), with file discovery moved from
remote globs to host-side resolution against the pushed model dirs.

Board control:
    Reuse the compiler's Torq control file and public board-lock API when
    available. Otherwise initialize the suite's local ADB pool. An explicit
    control file takes precedence over TORQ_BOARDS_CONTROL, followed by
    ~/.config/torq-control.json and the suite-local board_control.json.

Environment variables:
    TORQ_DUT_SERIAL          pin this specific board through the pool lock
    TORQ_DUT_REMOTE_ROOT     repo root on the DUT (default: /home/torq-examples)
    TORQ_DUT_RUNTIME_WHEEL   host path to the aarch64 torq-runtime wheel (required)
    TORQ_DUT_RUNTIME_WHEEL_SHA256  SHA-256 of the source runtime wheel
    TORQ_DUT_KO              host path to syna_npu.ko, or "on_board_default"
    TORQ_ASTRA_SL_RELEASE_SHA256   SHA-256 of the source astra-release.tar.gz
    TORQ_DUT_KO_SHA256       SHA-256 of the source syna_npu.ko
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if __package__:
    from .board_control import (
        AdbBoardControl, BoardControlError, create_board_control, resolve_board_control_file,
    )
    from .generate_test_summary import parse_run_metrics
else:
    from board_control import (
        AdbBoardControl, BoardControlError, create_board_control, resolve_board_control_file,
    )
    from generate_test_summary import parse_run_metrics

if TYPE_CHECKING:
    from torq.lab.pipeline.remote import RemoteCommandRunner

try:
    from torq.lab.pipeline.remote import RemoteCommandError, remote_command_runner_factory
except ImportError as exc:
    _TORQ_REMOTE_IMPORT_ERROR = exc

    class RemoteCommandError(RuntimeError):
        pass

    def remote_command_runner_factory(*args, **kwargs):
        raise RemoteCommandError(
            "torq.lab.pipeline.remote is unavailable; install a compatible "
            f"torq-compiler wheel: {_TORQ_REMOTE_IMPORT_ERROR}"
        )

# ---------------------------------------------------------------------------
# Per-demo specification table.
#
# app_dir / model_dirs mirror torq-examples' setup_demos.py layout
# (model_dirs are relative to <checkout>/models). Keep in sync with it.
# builder=None means "known debt": the demo's infer.py CLI is not covered by
# a command builder yet (same gap as the legacy suite for these demos);
# models are still pushed and reported as skipped.
# ---------------------------------------------------------------------------

DEMO_SPECS: dict[str, dict] = {
    "gemma3": {
        "app_dir": "gemma3",
        "model_dirs": ["Synaptics/gemma-3-270-GPTQ-int4-it-torq"],
        "builder": "llm_chat",
        "expect": "Agent:",
    },
    "functiongemma": {
        "app_dir": "functiongemma",
        "model_dirs": ["Synaptics/functiongemma-270m-it-torq"],
        # same model structure as gemma3, but its infer.py is registered with
        # with_instruct=False: no --instruct-model flag. Skip freshness checks
        # and sibling batched-prefill auto-discovery for the test run.
        "builder": "llm_chat_plain",
        "extra_flags": "--no-refresh --no-batch-prefill-model",
        "expect": "Agent:",
    },
    "LiquidAI-LFM2.5": {
        "app_dir": "LiquidAI/LiquidAI-LFM2.5",
        "model_dirs": ["Synaptics/LiquidAI-LFM2.5-230M"],
        "builder": "llm_chat_body",
        "expect": None,
    },
    "moonshine": {
        "app_dir": "moonshine",
        "model_dirs": ["Synaptics/moonshine-tiny-bf16-torq"],
        "builder": "asr",
        "need_wav": True,
        "expect": None,
    },
    "moonshine_streaming": {
        "app_dir": "moonshine_streaming",
        "model_dirs": ["Synaptics/moonshine-streaming-tiny-torq"],
        "builder": "asr_streaming",
        "need_wav": True,
        "expect": None,
    },
    "LiquidAI-LFM2-VL-450M": {
        "app_dir": "LiquidAI/LiquidAI-LFM2-VL-450M",
        "model_dirs": ["Synaptics/LiquidAI-LFM2-VL-450M"],
        "builder": "vl",
        "expect": None,
    },
    "object_detection": {
        "app_dir": "object_detection",
        "model_dirs": [
            "Synaptics/yolov8-od-nano-320-int8-torq",
            "Synaptics/yolov26n_od",
        ],
        "builder": "od",
        "expect": None,
    },
    "pose_estimation": {
        "app_dir": "pose_estimation",
        "model_dirs": ["Synaptics/yolov8-pose-nano-320-int8-torq"],
        "builder": "pose",
        "expect": None,
    },
    "face_id": {
        "app_dir": "Face_ID",
        "model_dirs": ["Synaptics/face-id-torq"],
        "builder": "face",
        "expect": None,
    },
    "qwen2_5": {
        "app_dir": "qwen2_5",
        "model_dirs": ["Synaptics/Qwen2.5-0.5B-Instruct-GPTQ-int4-torq"],
        # instruct model; infer.py now reuses add_llm_inference_args (same CLI as gemma3)
        "builder": "llm_chat",
        "expect": "Agent:",
    },
    "qwen3": {
        "app_dir": "qwen3",
        "model_dirs": ["Synaptics/Qwen3-0.6B-GPTQ-int4-torq"],
        # base model (no -Instruct); same CLI as gemma3 minus --instruct-model.
        # --no-thinking: default thinking mode spends the whole context on
        # reasoning for a short prompt and emits "[No answer: context was full]"
        # instead of answering; --no-thinking makes it answer directly.
        "builder": "llm_chat_plain",
        "extra_flags": "--no-thinking",
        "expect": "Agent:",
    },
    "EmbeddingGemma-2": {
        "app_dir": "EmbeddingGemma-2",
        "model_dirs": ["Synaptics/Google-EmbeddingGemma-2"],
        "builder": "embed",
        "expect": None,
    },
}


class DutDeployError(RuntimeError):
    pass


ON_BOARD_DEFAULT_KO = "on_board_default"


@dataclass
class PhaseResult:
    phase: str
    returncode: int
    stdout: str = ""
    stderr: str = ""
    commands: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.returncode == 0


def _file_size(path: str) -> str:
    try:
        n = float(Path(path).stat().st_size)
    except OSError:
        return "?"
    for unit in ("B", "K", "M", "G"):
        if n < 1024 or unit == "G":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return "?"


def _walk_files(directory: Path, maxdepth: int = 4):
    for root, dirs, files in os.walk(directory):
        rel_parts = len(Path(root).relative_to(directory).parts)
        if rel_parts >= maxdepth:
            dirs.clear()
            continue
        for name in sorted(files):
            yield Path(root) / name


def _first_match(directory: Path, patterns: list[str], maxdepth: int = 4) -> Path | None:
    """Recursive first-match by file name (fnmatch); mirrors the legacy remote
    finder (_find_remote_first_match, maxdepth=4)."""
    for path in _walk_files(directory, maxdepth):
        if any(fnmatch.fnmatchcase(path.name, pat) for pat in patterns):
            return path
    return None


def _all_matches(directory: Path, pattern: str, maxdepth: int = 4) -> list[Path]:
    return [
        path for path in _walk_files(directory, maxdepth)
        if fnmatch.fnmatchcase(path.name, pattern)
    ]


def _image_decoder_prefix(vmfb_path: str) -> str:
    """Return the shared prefix from an A/B image-decoder VMFB path."""
    match = re.fullmatch(
        r"(?P<prefix>.+_)[AB](?:_[^/]*)?\.vmfb(?:\..*)?",
        vmfb_path,
    )
    if match is None:
        raise DutDeployError(
            "Could not derive image-decoder prefix from VMFB path: " + vmfb_path
        )
    return match.group("prefix")


PROFILE_METRIC_LABELS = (
    "Avg CPU usage",
    "Avg DRAM footprint",
    "Avg NPU usage",
    "Avg inference time",
    "Avg memory usage",
    "Peak DRAM footprint",
    "Peak memory usage",
)


def parse_profile_metrics(output: str) -> dict[str, str]:
    """Extract the seven metrics emitted by torq-examples/profile.py."""
    metrics: dict[str, str] = {}
    for line in output.splitlines():
        normalized = line.strip()
        if not normalized:
            continue
        for label in PROFILE_METRIC_LABELS:
            match = re.search(re.escape(label), normalized, flags=re.IGNORECASE)
            if match is None:
                continue
            value = normalized[match.end():].strip()
            if value.startswith(":"):
                value = value[1:].strip()
            metrics[label] = value
            break
    return metrics


def _profile_vmfb_files(directory: Path, maxdepth: int = 4) -> list[Path]:
    """Strict VMFB modules: names ending in .vmfb or .vmfb.trim only
    (excludes HF download sidecars .vmfb.lock / .vmfb.metadata)."""
    return sorted(
        path for path in _walk_files(directory, maxdepth)
        if path.name.endswith((".vmfb", ".vmfb.trim"))
    )


class DutDeployRunner:
    def __init__(
        self, examples_root: Path, demos: list[str] | None = None,
        *, board_control_file: str | Path | None = None,
    ):
        self.examples_root = Path(examples_root).resolve()
        self.model_dirs: dict[str, Path] = {}
        self.use_prepared_model_dirs = False
        self.demos = demos or sorted(DEMO_SPECS)
        unknown = [d for d in self.demos if d not in DEMO_SPECS]
        if unknown:
            raise DutDeployError(f"unknown demo(s): {unknown}; known: {sorted(DEMO_SPECS)}")
        self.remote_root = os.getenv("TORQ_DUT_REMOTE_ROOT", "/home/torq-examples")
        self.wheel = os.getenv("TORQ_DUT_RUNTIME_WHEEL", "").strip()
        self.ko = os.getenv("TORQ_DUT_KO", "").strip()
        self.log_dir = self.examples_root / "logs"
        self.board_control_file = str(resolve_board_control_file(board_control_file))
        self.board_control = None
        self.serial = ""
        self._board_user = ""
        self._private_key: str | None = None
        self._board_context = None
        self._wav_cache: dict[str, Path] = {}
        self._registry_cache: dict | None = None
        self._runtime_version_cache: str | None = None
        self._command_runner: RemoteCommandRunner | None = None

    def _local_model_dir(self, repo_id: str) -> Path:
        if self.use_prepared_model_dirs:
            if repo_id not in self.model_dirs:
                raise DutDeployError(f"No prepared model directory for {repo_id}")
            return self.model_dirs[repo_id]
        return self.model_dirs.get(repo_id, self.examples_root / "models" / repo_id)

    # ------------------------------------------------- spec resolution
    def _registry(self) -> dict:
        """The suite's demo_registry, derived from setup_demos.py's import
        structure - the authoritative source for app dirs and model repos.
        Empty dict in standalone mode (module not importable)."""
        if self._registry_cache is not None:
            return self._registry_cache
        try:
            from tests_host import demo_registry
            self._registry_cache = demo_registry.demo_registry()
        except Exception:
            self._registry_cache = {}
        return self._registry_cache

    def _spec_for(self, demo: str) -> dict:
        """DEMO_SPECS entry, upgraded with registry-derived app_dir /
        model_dirs when available (table stays as standalone fallback)."""
        spec = dict(DEMO_SPECS[demo])
        reg = self._registry()
        if reg:
            rs = reg.get(demo)
            if rs is not None:
                if rs.app_dir:
                    spec["app_dir"] = rs.app_dir
                repos = [repo_id for _name, repo_id in rs.setup_model_repositories]
                if repos:
                    spec["model_dirs"] = repos
        return spec

    # ------------------------------------------------------- remote commands
    def _get_command_runner(self) -> RemoteCommandRunner:
        if not self.serial:
            raise DutDeployError("Acquire a DUT board before using remote commands")
        if self._command_runner is None:
            address = (
                f"{self._board_user}@{self.serial}" if self._board_user else self.serial
            )
            if self._private_key is None:
                self._command_runner = remote_command_runner_factory(address)
            else:
                self._command_runner = remote_command_runner_factory(
                    address, ssh_private_key=self._private_key,
                )
        return self._command_runner

    def _shell(self, script: str, check: bool = True, timeout: int = 3600) -> PhaseResult:
        try:
            proc = self._get_command_runner().run_cmd_result(script, timeout=timeout)
        except (RemoteCommandError, OSError) as exc:
            raise DutDeployError(f"ADB shell execution failed: {exc}") from exc
        result = PhaseResult("shell", proc.returncode, proc.stdout, proc.stderr)
        # Record the exact host-side command so the phase log is reproducible
        # by someone who has never seen this repo.
        result.commands = [shlex.join(proc.args)]
        return result

    def _push(self, src: str, dst: str, *, timeout: int = 3600) -> PhaseResult:
        try:
            proc = self._get_command_runner().copy_files(
                src, dst, board_dst=True, timeout=timeout, check=False,
            )
        except (RemoteCommandError, OSError) as exc:
            raise DutDeployError(f"ADB file upload failed: {exc}") from exc
        result = PhaseResult("push", proc.returncode, proc.stdout, proc.stderr)
        result.commands = [shlex.join(proc.args)]
        return result

    def _board_setup_control(self):
        if self.board_control is not None and not isinstance(self.board_control, AdbBoardControl):
            return self.board_control
        from torq.lab.boards import LocalAdbBoardsControl

        return LocalAdbBoardsControl(self.board_control_file)

    def _run_board_setup_phase(
        self,
        phase: str,
        info: str,
        *,
        upload_phase: str | None = None,
        **setup_options,
    ) -> PhaseResult:
        command_results: list[subprocess.CompletedProcess[str]] = []
        error = None
        try:
            self._board_setup_control().setup_board(
                self.serial,
                runner=self._get_command_runner(),
                command_results=command_results,
                **setup_options,
            )
        except (DutDeployError, RemoteCommandError, OSError, ValueError) as exc:
            error = exc

        commands = []
        for result in command_results:
            args = result.args
            commands.append(shlex.join(args) if isinstance(args, (list, tuple)) else str(args))

        stdout_parts = [result.stdout for result in command_results if result.stdout]
        stderr_parts = [result.stderr for result in command_results if result.stderr]
        stdout = info + "\n".join(stdout_parts)
        stderr = "\n".join(stderr_parts)
        failed = next(
            (result for result in command_results if result.returncode),
            None,
        )
        if failed is not None and not stderr.strip():
            args = failed.args
            command = shlex.join(args) if isinstance(args, (list, tuple)) else str(args)
            stderr = f"remote command failed with exit code {failed.returncode}: {command}"
        if error is not None and failed is None:
            if isinstance(error, RemoteCommandError):
                if error.cmd not in commands:
                    commands.append(error.cmd)
                detail = error.output
            else:
                detail = str(error)
            if detail and detail not in stderr:
                if stderr and not stderr.endswith("\n"):
                    stderr += "\n"
                stderr += detail

        returncode = failed.returncode if failed is not None else int(error is not None)
        result_phase = phase
        if failed is not None and upload_phase is not None:
            args = failed.args
            if isinstance(args, (list, tuple)) and (
                "push" in args or (args and args[0] == "scp")
            ):
                result_phase = upload_phase
        return PhaseResult(
            result_phase,
            returncode,
            stdout=stdout,
            stderr=stderr,
            commands=commands,
        )

    def _runtime_version(self) -> str:
        """torq-runtime package version installed in the DUT venv (cached).

        profile.py runs after wheel-install, so torq-runtime is present by the
        time this is called. Queried once and reused across all profile records.
        """
        if self._runtime_version_cache is not None:
            return self._runtime_version_cache
        version = ""
        r = self._shell(
            f"cd {shlex.quote(self.remote_root)} && "
            f". {shlex.quote(self.remote_root + '/.venv/bin/activate')} && "
            f"pip show torq-runtime 2>/dev/null | grep -E '^Version:' || true",
            check=False,
        )
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "Version:":
                version = parts[1].strip()
                break
        self._runtime_version_cache = version
        return version

    def acquire_board(self) -> None:
        """Lock a board in an existing Torq allocation or the local ADB pool."""
        if self.serial:
            return
        pin = os.getenv("TORQ_DUT_SERIAL", "").strip()
        print(
            f"[dut_deploy] acquiring DUT board via shared board pool "
            f"(control file: {self.board_control_file}, pin: {pin or 'any free board'})"
        )
        try:
            if self.board_control is None:
                self.board_control = create_board_control(
                    self.board_control_file, address=pin or None,
                )
            ctx = self.board_control.board(address=pin or None)
            board_user, serial, private_key = ctx.__enter__()
        except (BoardControlError, OSError, ValueError) as exc:
            raise DutDeployError(f"Unable to acquire DUT board: {exc}") from exc
        self._board_context = ctx
        self.serial = serial
        self._board_user = board_user
        self._private_key = private_key
        print(f"[dut_deploy] acquired and locked DUT board: serial={serial}")

    def release_board(self) -> None:
        """Release the board lock held by this runner."""
        try:
            if self._command_runner is not None:
                try:
                    self._command_runner.close()
                finally:
                    self._command_runner = None
        finally:
            if self._board_context is not None:
                context, self._board_context = self._board_context, None
                try:
                    context.__exit__(None, None, None)
                    print(f"[dut_deploy] released DUT board: serial={self.serial}")
                finally:
                    self.serial = ""
                    self._board_user = ""
                    self._private_key = None

    # --------------------------------------------------------------- phases
    def phase_connectivity(self) -> PhaseResult:
        result = self._shell("echo ok && uname -m && whoami")
        result.stdout = (
            f"[dut_deploy] DUT check:\n"
            f"    serial: {self.serial}\n"
            f"    remote root: {self.remote_root}\n"
            f"    demos   : {', '.join(self.demos)}\n" + result.stdout
        )
        if result.passed and "aarch64" not in result.stdout:
            result.returncode = 1
            result.stderr += "\n[dut_deploy] DUT is not aarch64 - check TORQ_DUT_SERIAL"
        return result

    def _push_source_and_bootstrap_venv(self, info: str) -> PhaseResult:
        tar_cmd = (
            f"tar -cf - -C {shlex.quote(str(self.examples_root))} "
            f"--exclude=models --exclude=.git --exclude=logs ."
        )
        tar = subprocess.run(
            [
                "tar", "-cf", "-", "-C", str(self.examples_root),
                "--exclude=models", "--exclude=.git", "--exclude=logs", ".",
            ],
            capture_output=True,
        )
        if tar.returncode != 0:
            result = PhaseResult(
                "prepare-workspace", tar.returncode, info, tar.stderr.decode(errors="replace")
            )
            result.commands = [tar_cmd]
            return result
        try:
            stream = self._get_command_runner().run_cmd_result_with_input(
                ["tar", "-xf", "-", "-C", self.remote_root],
                tar.stdout,
                timeout=3600,
            )
        except (RemoteCommandError, OSError) as exc:
            raise DutDeployError(
                f"ADB source stream upload failed: {exc}"
            ) from exc
        stream_cmd = shlex.join(stream.args)
        if stream.returncode != 0:
            result = PhaseResult(
                "prepare-workspace", stream.returncode, info,
                stream.stderr,
            )
            result.commands = [tar_cmd, stream_cmd]
            return result
        script = (
            f"cd {shlex.quote(self.remote_root)} && "
            f"python3 -m venv --system-site-packages .venv && "
            f". .venv/bin/activate && "
            f"pip install --no-cache-dir -r requirements.txt"
        )
        result = self._shell(script, timeout=3600)
        result.commands = [tar_cmd, stream_cmd, *result.commands]
        result.stdout = info + result.stdout
        if result.passed:
            result.stdout += self._collect_metadata()
            result.stdout += self._collect_model_versions()
        return result

    def _collect_model_versions(self) -> str:
        """Read each model dir's .manifest.json (host side, written by
        setup_demos.py during host conversion) into
        logs/setup_model_versions.json for the report VERSION/revision
        columns. Demos without a manifest are reported as HEAD (untracked),
        matching the legacy convention."""
        lines = ["[dut_deploy] model version collection:"]
        data: dict[str, dict] = {}
        for demo in self.demos:
            spec = self._spec_for(demo)
            for model_rel in spec["model_dirs"]:
                if self.use_prepared_model_dirs and model_rel not in self.model_dirs:
                    data.setdefault(demo, {})[Path(model_rel).name] = {
                        "repo_id": model_rel, "version": "not prepared", "revision": "",
                    }
                    lines.append(f"    {model_rel}: not prepared")
                    continue
                model_dir = self._local_model_dir(model_rel)
                record = {
                    "repo_id": model_rel,
                    "version": "HEAD (untracked)",
                    "revision": "",
                }
                manifest = model_dir / ".manifest.json"
                if manifest.exists():
                    try:
                        parsed = json.loads(manifest.read_text(encoding="utf-8"))
                        record["version"] = (
                            parsed.get("version") or parsed.get("resolved_version")
                            or record["version"]
                        )
                        record["revision"] = (
                            parsed.get("revision") or parsed.get("commit") or ""
                        )
                    except (OSError, json.JSONDecodeError):
                        lines.append(f"    {model_rel}: (manifest unreadable)")
                data.setdefault(demo, {})[Path(model_rel).name] = record
                lines.append(
                    f"    {model_rel}: {record['version']} {record['revision'][:12]}"
                )
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "setup_model_versions.json").write_text(
                json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            lines.append("    -> logs/setup_model_versions.json")
        except OSError as exc:
            lines.append(f"    (write failed: {exc})")
        return "\n".join(lines) + "\n"

    def _collect_metadata(self) -> str:
        """Collect the report header anchors the legacy prepare stage used
        to provide (examples commit and DUT SDK revision)."""
        notes = ["[dut_deploy] metadata collection:"]
        # examples commit: read on the HOST checkout (the DUT copy has no .git)
        commit = ""
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.examples_root), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=30,
            )
            if proc.returncode == 0:
                commit = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            proc = None
        if commit:
            notes.append(f"    torq examples commit : {commit}")
        else:
            notes.append("    torq examples commit : (unavailable - not a git checkout or git missing)")
        # DUT SDK revision
        sdk = ""
        buildinfo = self._shell("cat /etc/buildinfo 2>/dev/null || true")
        for line in buildinfo.stdout.splitlines():
            m = re.match(r"^\s*SYNA_SDK_REVISION\s*=\s*(\S.*?)\s*$", line)
            if m:
                raw = m.group(1)
                full = re.fullmatch(r"[0-9]{12}_([0-9]{12})", raw)
                sdk = full.group(1) if full else raw
                break
        notes.append(f"    DUT SDK revision     : {sdk or '(not found in /etc/buildinfo)'}")
        # prepare_metadata.json (consumed by the report header + JSON export)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            runtime_wheel_sha256 = os.getenv(
                "TORQ_DUT_RUNTIME_WHEEL_SHA256", ""
            ).strip()
            astra_release_sha256 = os.getenv(
                "TORQ_ASTRA_SL_RELEASE_SHA256", ""
            ).strip()
            ko_sha256 = os.getenv("TORQ_DUT_KO_SHA256", "").strip()
            if self.ko == ON_BOARD_DEFAULT_KO:
                astra_release_status = "missing_or_expired"
                ko_source = ON_BOARD_DEFAULT_KO
            elif astra_release_sha256:
                astra_release_status = "downloaded"
                ko_source = "astra-sl-release"
            else:
                astra_release_status = "not_recorded"
                ko_source = "astra-sl-release" if self.ko else "not_recorded"
            (self.log_dir / "prepare_metadata.json").write_text(
                json.dumps(
                    {
                        "torq_examples_commit": commit,
                        "dut_sdk_version": sdk,
                        "torq_runtime_wheel_sha256": runtime_wheel_sha256,
                        "astra_sl_release_sha256": astra_release_sha256,
                        "astra_sl_release_status": astra_release_status,
                        "dut_ko_sha256": ko_sha256,
                        "dut_ko_source": ko_source,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        return "\n" + "\n".join(notes) + "\n"

    def phase_prepare_workspace(self) -> PhaseResult:
        """Wipe and rebuild the DUT workspace (fresh state, no pollution)."""
        info = (
            f"[dut_deploy] rebuild DUT workspace (stale files wiped):\n"
            f"    wipe   : rm -rf {self.remote_root}\n"
            f"    push   : {self.examples_root}  (excluding models/, .git/, logs/)\n"
            f"             -> {self.remote_root}\n"
            f"    venv   : python3 -m venv --system-site-packages .venv\n"
            f"    deps   : pip install -r requirements.txt (root)\n"
        )
        print(info)
        wipe = self._shell(
            f"rm -rf {shlex.quote(self.remote_root)} && "
            f"mkdir -p {shlex.quote(self.remote_root)}"
        )
        if not wipe.passed:
            result = PhaseResult("prepare-workspace", wipe.returncode, info, wipe.stderr)
            result.commands = wipe.commands
            return result
        return self._push_source_and_bootstrap_venv(info)

    def phase_push_models(
        self, demo_name: str | None = None, model_repo: str | None = None,
    ) -> PhaseResult:
        """Push selected model dirs, optionally restricted to one demo/repo."""
        if demo_name is not None and demo_name not in self.demos:
            raise DutDeployError(f"Demo {demo_name!r} is not selected for deployment")
        model_dirs: list[str] = []
        for demo in ([demo_name] if demo_name is not None else self.demos):
            for md in self._spec_for(demo)["model_dirs"]:
                if (model_repo is None or md == model_repo) and md not in model_dirs:
                    model_dirs.append(md)
        if model_repo is not None and not model_dirs:
            raise DutDeployError(f"Model repository {model_repo!r} is not selected for deployment")
        info_lines = ["[dut_deploy] push models:"]
        missing = []
        for md in model_dirs:
            local = self._local_model_dir(md)
            if not local.is_dir():
                missing.append(md)
                continue
            info_lines.append(f"    {md}  ({_file_size(str(local))})")
        info = "\n".join(info_lines) + "\n"
        info += f"    -> {self.remote_root}/models/<dir>\n"
        if missing:
            info += f"    MISSING on host: {missing}\n"
        print(info)

        phase = "push-models" if demo_name is None else (
            f"push-models-{demo_name}__{Path(model_repo).name}" if model_repo
            else f"push-models-{demo_name}"
        )
        result = PhaseResult(phase, 0, info, "")
        if missing:
            result.returncode = 1
            result.stderr = f"host-side models missing: {missing}\n"
        for md in model_dirs:
            if md in missing:
                continue
            local = self._local_model_dir(md)
            remote_parent = f"{self.remote_root}/models/{Path(md).parent}"
            mkdir = self._shell(f"mkdir -p {shlex.quote(remote_parent)}")
            result.commands.extend(mkdir.commands)
            if not mkdir.passed:
                result.returncode = 1
                result.stderr += f"\n[mkdir {md}] rc={mkdir.returncode}\n{mkdir.stderr}"
                continue
            upload = self._push(str(local), remote_parent, timeout=10800)
            result.commands.extend(upload.commands)
            if not upload.passed:
                result.returncode = 1
                result.stderr += f"\n[push {md}] rc={upload.returncode}\n{upload.stderr}"
                continue
            result.stdout += upload.stdout
            check = self._shell(
                f"test -d {shlex.quote(self.remote_root + '/models/' + md)}"
            )
            result.commands.extend(check.commands)
            if not check.passed:
                result.returncode = 1
                result.stderr += f"\n[verify {md}] model dir missing on DUT after push\n{check.stderr}"
        return result

    def phase_ko_swap(self) -> PhaseResult:
        if self.ko == ON_BOARD_DEFAULT_KO:
            info = (
                "[dut_deploy] using the kernel module already loaded on the DUT; "
                "no module replacement requested\n"
            )
            print(info)
            result = self._shell("grep -qE '^syna_npu[[:space:]]' /proc/modules")
            result.phase = "keep-on-board-ko"
            result.stdout = info + result.stdout
            if not result.passed:
                result.stderr = (
                    "on-board syna_npu module is not loaded; cannot use "
                    "on_board_default\n" + result.stderr
                )
            return result

        remote_ko = f"{self.remote_root}/syna_npu.ko"
        info = (
            f"[dut_deploy] kernel module swap:\n"
            f"    local : {self.ko}  ({_file_size(self.ko)})\n"
            f"    remote: {remote_ko}\n"
            f"    steps : shared board setup API (rmmod -> upload -> insmod -> verify)\n"
        )
        print(info)
        return self._run_board_setup_phase(
            "ko-swap",
            info,
            upload_phase="push-ko",
            local_ko_path=self.ko,
            remote_ko_path=remote_ko,
            continue_on_error=True,
        )

    def phase_wheel_install(self) -> PhaseResult:
        wheel_name = Path(self.wheel).name
        remote_wheel = f"/tmp/{wheel_name}"
        info = (
            f"[dut_deploy] push runtime wheel:\n"
            f"    local : {self.wheel}  ({_file_size(self.wheel)})\n"
            f"    remote: {remote_wheel}\n"
            f"    install into: {self.remote_root}/.venv  (pip --force-reinstall --no-deps)\n"
        )
        print(info)
        result = self._run_board_setup_phase(
            "wheel-install",
            info,
            upload_phase="push-wheel",
            local_runtime_wheel_path=self.wheel,
            remote_venv_path=f"{self.remote_root}/.venv",
        )
        if not result.passed:
            return result

        self._runtime_version_cache = None
        result.stdout += f"\n[dut_deploy] installed {wheel_name} on DUT\n"
        pip_list = self._shell(
            f"cd {shlex.quote(self.remote_root)} && "
            f". {shlex.quote(self.remote_root + '/.venv/bin/activate')} && pip list"
        )
        result.commands.extend(pip_list.commands)
        result.stdout += pip_list.stdout
        result.stderr += pip_list.stderr
        if not pip_list.passed:
            result.returncode = pip_list.returncode
            result.stderr += "\n[dut_deploy] failed to collect installed runtime metadata\n"
        elif not any(
            len(parts := line.split()) >= 2 and parts[0] == "torq-runtime"
            for line in pip_list.stdout.splitlines()
        ):
            result.returncode = 1
            result.stderr += "\n[dut_deploy] torq-runtime missing from installed DUT pip list\n"
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            pip_cmd = pip_list.commands[0] if pip_list.commands else "(pip list)"
            (self.log_dir / "dut_pip_list.log").write_text(
                f"returncode: {result.returncode}\n"
                f"$ {pip_cmd}\n\n"
                f"{pip_list.stdout if result.passed else ''}",
                encoding="utf-8",
            )
        except OSError as exc:
            result.returncode = 1
            result.stderr += f"\n[dut_deploy] failed to write installed runtime metadata: {exc}\n"
        return result

    # ------------------------------------------------- per-demo inference
    def _generate_wav(self, demo: str) -> Path:
        """1s of 16 kHz mono silence, same as the legacy DUT test wav."""
        if demo in self._wav_cache:
            return self._wav_cache[demo]
        path = Path("/tmp") / f"torq_deploy_{demo}_test.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 16000)
        self._wav_cache[demo] = path
        return path

    def _build_infer_commands(
        self, demo: str, model_dir: str | None = None,
    ) -> list[tuple[str, str, str | None, str, str]]:
        """Return (case_name, remote_command, expect_substring, repo_name, vmfb_name)
        tuples. vmfb_name is "" for whole-model-dir runs (ASR); then case_name stays
        demo:repo. Otherwise case_name is demo:repo:vmfb so the per-model-file record
        joins the profile records by the same key."""
        spec = self._spec_for(demo)
        builder = spec["builder"]
        app_dir = f"{self.remote_root}/{spec['app_dir']}"
        activate = f". {shlex.quote(self.remote_root + '/.venv/bin/activate')}"
        out: list[tuple[str, str, str | None, str, str]] = []
        expect = spec.get("expect")
        model_dirs = spec["model_dirs"]
        if model_dir is not None:
            if model_dir not in model_dirs:
                raise DutDeployError(
                    f"{demo}: model dir {model_dir} not in spec {model_dirs}"
                )
            model_dirs = [model_dir]

        def rel(model_rel: str, *parts: str) -> str:
            return f"{self.remote_root}/models/{model_rel}/{'/'.join(parts)}"

        for model_rel in model_dirs:
            local_model = self._local_model_dir(model_rel)
            mdir = f"{self.remote_root}/models/{model_rel}"
            repo_name = Path(model_rel).name
            if builder in ("llm_chat", "llm_chat_plain"):
                tail = (
                    " --instruct-model"
                    if builder == "llm_chat"
                    else (" " + spec["extra_flags"] if spec.get("extra_flags") else "")
                )
                main = _first_match(local_model, ["transformer*.vmfb*", "model*.vmfb*"])
                if main is None:
                    raise DutDeployError(f"{demo}: no main vmfb in {model_rel}")
                main_r = rel(model_rel, main.name)
                lm_head_arg = ""
                if "transformer" in main.name.lower():
                    lm = _first_match(local_model, ["lm_head*.vmfb*"])
                    if lm is not None:
                        lm_head_arg = f" --lm-head {shlex.quote(rel(model_rel, lm.name))}"
                prompt = "Hello, briefly introduce yourself."
                out.append((
                    f"{demo}:{repo_name}:{main.name}",
                    f"cd {shlex.quote(app_dir)} && {activate} && "
                    f"printf '%s\\n%s\\n' {shlex.quote(prompt)} quit | "
                    f"python src/infer.py -m {shlex.quote(main_r)}{lm_head_arg}{tail}",
                    expect,
                    repo_name,
                    main.name,
                ))
            elif builder == "llm_chat_body":
                main = _first_match(local_model, ["body*.vmfb*", "transformer*.vmfb*"]) or \
                       _first_match(local_model, ["model*.vmfb*"])
                if main is None:
                    raise DutDeployError(f"{demo}: no main vmfb in {model_rel}")
                lm_head_arg = ""
                lm = _first_match(local_model, ["lm_head*.vmfb*"])
                if lm is not None:
                    lm_head_arg = f" --lm-head {shlex.quote(rel(model_rel, lm.name))}"
                prompt = "Hello, briefly introduce yourself."
                out.append((
                    f"{demo}:{repo_name}:{main.name}",
                    f"cd {shlex.quote(app_dir)} && {activate} && "
                    f"printf '%s\\n%s\\n' {shlex.quote(prompt)} quit | "
                    f"python src/infer.py -m {shlex.quote(rel(model_rel, main.name))}"
                    f"{lm_head_arg} --instruct-model",
                    expect,
                    repo_name,
                    main.name,
                ))
            elif builder in ("asr", "asr_streaming"):
                wav_local = self._generate_wav(demo)
                wav_remote = f"{self.remote_root}/refactor_inputs/{demo}.wav"
                out.append((
                    f"{demo}:{repo_name}",
                    f"cd {shlex.quote(app_dir)} && {activate} && "
                    f"python src/infer.py -m {shlex.quote(mdir)}"
                    + (f" {shlex.quote(wav_remote)}" if builder == "asr"
                       else f" --wav {shlex.quote(wav_remote)}"),
                    expect,
                    repo_name,
                    "",
                ))
            elif builder == "vl":
                main = _first_match(local_model, ["decoder_nolm*.vmfb*", "model*.vmfb*"])
                lm = _first_match(local_model, ["lm_head*.vmfb*"])
                vision = _first_match(local_model, ["vision_encoder*.vmfb*"])
                dec_a = _first_match(local_model, ["decoder_image*_A*.vmfb*"])
                dec_b = _first_match(local_model, ["decoder_image*_B*.vmfb*"])
                image = _first_match(local_model, ["*.jpg", "*.jpeg", "*.png"])
                for needed, label in ((main, "decoder_nolm"), (lm, "lm_head"),
                                      (vision, "vision_encoder"), (dec_a, "image_decoder_A"),
                                      (dec_b, "image_decoder_B"), (image, "image")):
                    if needed is None:
                        raise DutDeployError(f"{demo}: missing {label} file in {model_rel}")
                prefix = _image_decoder_prefix(dec_a.name)
                if _image_decoder_prefix(dec_b.name) != prefix:
                    raise DutDeployError(
                        f"{demo}: image-decoder A/B files do not share a prefix"
                    )
                prompt = "What is in this image?"
                out.append((
                    f"{demo}:{repo_name}:{main.name}",
                    f"cd {shlex.quote(app_dir)} && {activate} && "
                    f"python src/infer.py --model {shlex.quote(rel(model_rel, main.name))} "
                    f"--lm-head {shlex.quote(rel(model_rel, lm.name))} "
                    f"--vision {shlex.quote(mdir + '/' + str(vision.relative_to(local_model)))} "
                    f"--image-decoder {shlex.quote(mdir + '/' + prefix)} "
                    f"--image {shlex.quote(mdir + '/' + str(image.relative_to(local_model)))} "
                    f"--prompt {shlex.quote(prompt)}",
                    expect,
                    repo_name,
                    main.name,
                ))
            elif builder == "od":
                image = _first_match(local_model, ["*.jpg", "*.jpeg", "*.png"])
                labels = _first_match(local_model, ["labels.json"])
                if image is None or labels is None:
                    raise DutDeployError(f"{demo}: missing sample image or labels.json in {model_rel}")
                # exact .vmfb only: HF download sidecars (.vmfb.lock,
                # .vmfb.metadata, .cache/) must never be treated as modules
                for vmfb in _all_matches(local_model, "*.vmfb"):
                    name_l = vmfb.name.lower()
                    variant = "yolov8"
                    if "yolo26s" in name_l:
                        variant = "yolo26s"
                    elif "yolo26n" in name_l or "yolov26n" in Path(model_rel).name.lower():
                        variant = "yolo26n"
                    out.append((
                        f"{demo}:{Path(model_rel).name}:{vmfb.name}",
                        f"cd {shlex.quote(app_dir)} && {activate} && "
                        f"python src/infer.py --model {shlex.quote(mdir + '/' + str(vmfb.relative_to(local_model)))} "
                        f"--image {shlex.quote(mdir + '/' + str(image.relative_to(local_model)))} "
                        f"--labels {shlex.quote(mdir + '/' + str(labels.relative_to(local_model)))} "
                        f"--variant {shlex.quote(variant)} --device torq --device-io",
                        expect,
                        repo_name,
                        vmfb.name,
                    ))
            elif builder == "pose":
                image = _first_match(local_model, ["*.jpg", "*.jpeg", "*.png"])
                if image is None:
                    raise DutDeployError(f"{demo}: missing sample image in {model_rel}")
                # exact .vmfb only (see object_detection note above)
                for vmfb in _all_matches(local_model, "*.vmfb"):
                    out.append((
                        f"{demo}:{Path(model_rel).name}:{vmfb.name}",
                        f"cd {shlex.quote(app_dir)} && {activate} && "
                        f"python src/infer.py --model {shlex.quote(mdir + '/' + str(vmfb.relative_to(local_model)))} "
                        f"--image {shlex.quote(mdir + '/' + str(image.relative_to(local_model)))} --device torq --device-io",
                        expect,
                        repo_name,
                        vmfb.name,
                    ))
            elif builder == "face":
                main = _first_match(local_model, ["face_detection.vmfb*"])
                image = _first_match(local_model, ["face.jpg", "*.jpg", "*.jpeg", "*.png"])
                if main is None or image is None:
                    raise DutDeployError(f"{demo}: missing model or sample image in {model_rel}")
                out.append((
                    f"{demo}:{repo_name}:{main.name}",
                    f"cd {shlex.quote(app_dir)} && {activate} && "
                    f"python src/infer.py --model {shlex.quote(mdir + '/' + str(main.relative_to(local_model)))} "
                    f"--image {shlex.quote(mdir + '/' + str(image.relative_to(local_model)))} --device torq --device-io",
                    expect,
                    repo_name,
                    main.name,
                ))
            elif builder == "embed":
                # EmbeddingGemma-2: whole-model-dir run (like ASR), case is demo:repo.
                # Text-only query session: the model dir ships a 0-byte example image
                # and no example audio, and torq cannot load audio+image in one
                # session (NPU mapping budget). The single vmfb="" record maps every
                # profiled vmfb to this run's status (asr precedent).
                q1 = "a fluffy tabby and white cat with bright blue eyes"
                q2 = "a dog barking and growling"
                out.append((
                    f"{demo}:{repo_name}",
                    f"cd {shlex.quote(app_dir)} && {activate} && "
                    f"python src/infer.py -m {shlex.quote(mdir)} "
                    f"--queries {shlex.quote(q1)} {shlex.quote(q2)}",
                    expect,
                    repo_name,
                    "",
                ))
        return out

    def phase_infer(self, demo: str, model_dir: str | None = None) -> PhaseResult:
        """Demo deps + inputs + inference commands for one model dir.

        Runs every vmfb for the given model_dir (or all model_dirs when
        model_dir is None, standalone driver) without short-circuiting, and
        writes a per-demo merged {demo}_infer.json keyed by demo:repo:vmfb so
        the report can show each model file's inference status independently.
        """
        spec = self._spec_for(demo)
        repo = Path(model_dir).name if model_dir else ""
        base_phase = f"infer-{demo}__{repo}" if repo else f"infer-{demo}"

        if spec["builder"] is None:
            info = (
                f"[dut_deploy] infer {demo}: SKIP - known debt: {spec.get('debt', 'no builder')}\n"
                f"    (model dirs were pushed: {spec['model_dirs']})\n"
            )
            print(info)
            self._write_infer_json(demo, [{
                "demo_name": demo,
                "case_name": f"{demo}:{repo}" if repo else demo,
                "target": self.serial,
                "repo": repo,
                "vmfb": "",
                "command": "",
                "status": "skipped",
                "note": f"known debt: {spec.get('debt', 'no builder')}",
                "metrics": {},
            }])
            return PhaseResult(base_phase, 0, info)

        info_lines = [f"[dut_deploy] infer {demo} (model {repo or 'ALL'}):"]
        app_reqs = f"{self.remote_root}/{spec['app_dir']}/requirements.txt"
        info_lines.append(f"    deps   : {app_reqs}  -> pip install into .venv")
        commands = self._build_infer_commands(demo, model_dir)
        for case_name, cmd, _expect, _r, _v in commands:
            info_lines.append(f"    case   : {case_name}")
        if spec.get("need_wav"):
            wav = self._generate_wav(demo)
            info_lines.append(f"    wav    : {wav}  -> {self.remote_root}/refactor_inputs/{demo}.wav")
        info = "\n".join(info_lines) + "\n"
        print(info)

        prep_script = (
            f"mkdir -p {shlex.quote(self.remote_root + '/refactor_inputs')} && "
            f"if [ -f {shlex.quote(app_reqs)} ]; then "
            f". {shlex.quote(self.remote_root + '/.venv/bin/activate')} && "
            f"pip install --no-cache-dir -r {shlex.quote(app_reqs)}; "
            f"else echo 'no per-demo requirements for {demo}'; fi"
        )
        prep = self._shell(prep_script)
        prep.stdout = info + prep.stdout
        if not prep.passed:
            prep.phase = base_phase
            return prep
        phase_commands: list[str] = list(prep.commands)
        if spec.get("need_wav"):
            wav = self._generate_wav(demo)
            wav_remote = f"{self.remote_root}/refactor_inputs/{demo}.wav"
            upload = self._push(str(wav), wav_remote)
            phase_commands.extend(upload.commands)
            if not upload.passed:
                prep.returncode = 1
                prep.commands = phase_commands
                prep.stderr += f"\n[wav push {demo}] rc={upload.returncode}\n{upload.stderr}"
                prep.phase = base_phase
                return prep

        records: list[dict] = []
        combined = PhaseResult(base_phase, 0, "", "")
        combined.commands = phase_commands
        for case_name, cmd, expect, rname, vmfb in commands:
            case = self._shell(cmd, timeout=1800)
            metrics = parse_run_metrics(
                case.stdout + "\n" + case.stderr,
                per_frame=spec["builder"] in {"od", "pose", "face"},
            )
            combined.commands.extend(case.commands)
            case.stdout = f"===== case {case_name} =====\n$ {cmd}\n{case.stdout}"
            status = "pass"
            if not case.passed:
                status = "fail"
            elif expect and expect not in case.stdout:
                status = "fail"
                case.returncode = 1
                case.stderr += f"\n[dut_deploy] expected {expect!r} in output, not found"
            combined.stdout += case.stdout + "\n"
            combined.stderr += case.stderr
            if status == "fail" and combined.returncode == 0:
                combined.returncode = case.returncode or 1
            records.append({
                "demo_name": demo,
                "case_name": case_name,
                "target": self.serial,
                "repo": rname,
                "vmfb": vmfb,
                "command": cmd,
                "status": status,
                "note": "",
                "metrics": metrics,
            })
        self._write_infer_json(demo, records)
        failed = [r["case_name"] for r in records if r["status"] != "pass"]
        if failed:
            combined.stderr += (
                f"\n[dut_deploy] infer {demo} (model {repo or 'ALL'}): "
                f"{len(failed)}/{len(records)} model file(s) failed: {', '.join(failed)}"
            )
        return combined

    # ------------------------------------------------------------- profiling
    def _profile_targets(
        self, demo: str, model_dir: str | None = None,
    ) -> list[tuple[str, str]]:
        """(case_name, remote model path) pairs to profile for one demo.

        Mirrors the legacy _profile_model_paths semantics with host-side,
        strict file matching. When model_dir is given, only that model dir is
        targeted (per-model-dir test case); otherwise all of the demo's dirs.
        """
        spec = self._spec_for(demo)
        primary: dict[str, list[str]] = {
            "gemma3": ["transformer*.vmfb", "model.vmfb.trim", "model*.vmfb"],
            "LiquidAI-LFM2.5-230M": ["body*.vmfb", "model*.vmfb"],
            "LiquidAI-LFM2.5": ["body*.vmfb", "transformer*.vmfb", "model*.vmfb"],
            "LiquidAI-LFM2-VL-450M": ["decoder_nolm*.vmfb", "model*.vmfb"],
            "moonshine": ["encoder.vmfb"],
            "moonshine_streaming": ["encoder.vmfb"],
        }
        model_dirs = spec["model_dirs"]
        if model_dir is not None:
            if model_dir not in model_dirs:
                raise DutDeployError(f"{demo}: model dir {model_dir} not in spec {model_dirs}")
            model_dirs = [model_dir]
        targets: list[tuple[str, str]] = []
        for model_rel in model_dirs:
            local_model = self._local_model_dir(model_rel)
            mdir = f"{self.remote_root}/models/{model_rel}"
            dir_name = Path(model_rel).name
            if demo in primary:
                found = _first_match(local_model, primary[demo])
                if found is None:
                    raise DutDeployError(
                        f"{demo}: no profileable VMFB matching {primary[demo]} in {model_rel}"
                    )
                targets.append(
                    (f"{demo}:{dir_name}:{found.name}", mdir + "/" + found.name)
                )
            else:
                files = _profile_vmfb_files(local_model)
                if not files:
                    raise DutDeployError(f"{demo}: no profileable VMFB in {model_rel}")
                for found in files:
                    targets.append((
                        f"{demo}:{dir_name}:{found.name}",
                        mdir + "/" + str(found.relative_to(local_model)),
                    ))
        return targets

    def _write_demo_json(self, demo: str, kind: str, records: list[dict]) -> None:
        """Merge `records` into the per-demo {demo}_{kind}.json, dedup by
        (demo_name, case_name, repo). Multi-repo demos are inferred/profiled in
        separate per-model-dir calls and must not clobber each other, so the
        file is read-back and unioned instead of overwritten."""
        path = self.log_dir / f"{demo}_{kind}.json"
        existing: list[dict] = []
        try:
            if path.exists():
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = []
        seen = {(r.get("demo_name"), r.get("case_name"), r.get("repo", ""))
                for r in existing}
        merged = list(existing)
        for r in records:
            key = (r.get("demo_name"), r.get("case_name"), r.get("repo", ""))
            if key in seen:
                continue
            seen.add(key)
            merged.append(r)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(merged, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _write_infer_json(self, demo: str, records: list[dict]) -> None:
        self._write_demo_json(demo, "infer", records)

    def _write_profile_json(self, demo: str, records: list[dict]) -> None:
        self._write_demo_json(demo, "profile", records)

    def phase_profile(self, demo: str, model_dir: str | None = None) -> PhaseResult:
        """Profile a demo's VMFBs via the repo-root profile.py.

        Runs every profile target for the given model_dir (or all model_dirs
        when model_dir is None, standalone driver) without short-circuiting,
        and writes a per-demo merged {demo}_profile.json keyed by
        demo:repo:vmfb where each record carries its own status
        (pass / fail / missing-metrics).
        """
        spec = self._spec_for(demo)
        repo = Path(model_dir).name if model_dir else ""
        base_phase = f"profile-{demo}__{repo}" if repo else f"profile-{demo}"
        try:
            targets = self._profile_targets(demo, model_dir)
        except DutDeployError as exc:
            return PhaseResult(base_phase, 1, "", str(exc))
        info = f"[dut_deploy] profile {demo} model {repo or 'ALL'} (profile.py --repeat 3):\n" + "".join(
            f"    case: {name}\n        model: {path}\n" for name, path in targets
        )
        print(info)
        # ensure per-demo requirements (legacy flow installed them before
        # profiling too; debt demos skip the infer phase and would miss it)
        app_reqs = f"{self.remote_root}/{spec['app_dir']}/requirements.txt"
        deps_script = (
            f"if [ -f {shlex.quote(app_reqs)} ]; then "
            f". {shlex.quote(self.remote_root + '/.venv/bin/activate')} && "
            f"pip install --no-cache-dir -r {shlex.quote(app_reqs)}; "
            f"else echo 'no per-demo requirements for {demo}'; fi"
        )
        deps = self._shell(deps_script)
        if not deps.passed:
            deps.phase = base_phase
            deps.stdout = info + deps.stdout
            deps.stderr += "\n[dut_deploy] per-demo dependency install failed before profiling"
            return deps
        check = self._shell(
            f"test -f {shlex.quote(self.remote_root + '/profile.py')} && echo PROFILE_ENTRY_OK"
        )
        if "PROFILE_ENTRY_OK" not in check.stdout:
            check.commands = [*deps.commands, *check.commands]
            check.phase = base_phase
            check.stdout = info + check.stdout
            check.stderr += "\n[dut_deploy] profile.py missing at DUT repo root"
            return check

        records: list[dict] = []
        combined = PhaseResult(base_phase, 0, info, "")
        combined.commands = [*deps.commands, *check.commands]
        runtime_version = self._runtime_version()
        for case_name, model_path in targets:
            command = (
                f"cd {shlex.quote(self.remote_root)} && "
                f". {shlex.quote(self.remote_root + '/.venv/bin/activate')} && "
                f"python profile.py {shlex.quote(model_path)} --repeat 3"
            )
            case = self._shell(command, timeout=3600)
            combined.commands.extend(case.commands)
            case.stdout = f"===== case {case_name} =====\n$ {command}\n{case.stdout}"
            combined.stdout += case.stdout + "\n"
            combined.stderr += case.stderr
            parts = case_name.split(":")
            rname = parts[1] if len(parts) >= 2 else ""
            vmfb = parts[2] if len(parts) >= 3 else ""
            status = "pass"
            note = ""
            metrics: dict = {}
            if not case.passed:
                status = "fail"
                note = f"profile command rc={case.returncode}"
            else:
                metrics = parse_profile_metrics(case.stdout)
                missing = [label for label in PROFILE_METRIC_LABELS if label not in metrics]
                if missing:
                    status = "missing-metrics"
                    note = "missing: " + ", ".join(missing)
            if status != "pass" and combined.returncode == 0:
                combined.returncode = 1
            records.append({
                "demo_name": demo,
                "case_name": case_name,
                "target": self.serial,
                "runtime_version": runtime_version,
                "model_path": model_path,
                "command": command,
                "repo": rname,
                "vmfb": vmfb,
                "status": status,
                "note": note,
                "metrics": metrics,
            })
        self._write_profile_json(demo, records)
        failed = [r["case_name"] for r in records if r["status"] != "pass"]
        combined.stdout += (
            f"[dut_deploy] profiled {len(records)} model(s) for {demo} "
            f"model {repo or 'ALL'}\n"
        )
        if failed:
            combined.stderr += (
                f"\n[dut_deploy] profile {demo} model {repo or 'ALL'}: "
                f"{len(failed)}/{len(records)} model file(s) not passing: "
                f"{', '.join(failed)}"
            )
        return combined

    # ----------------------------------------------------------------- logs
    def _write_log(self, result: PhaseResult) -> None:
        try:
            safe = result.phase.replace(":", "_")
            self.log_dir.mkdir(parents=True, exist_ok=True)
            commands_block = ""
            if result.commands:
                commands_block = (
                    "----- commands (reproduce from host) -----\n"
                    + "".join(f"$ {c}\n" for c in result.commands)
                    + "\n"
                )
            (self.log_dir / f"dut_deploy_{safe}.log").write_text(
                f"returncode: {result.returncode}\n\n"
                f"{commands_block}"
                f"----- stdout -----\n{result.stdout}\n"
                f"----- stderr -----\n{result.stderr}\n",
                encoding="utf-8",
            )
        except OSError:
            pass


# --------------------------------------------------------------------------
# Standalone debug driver (no tests_host / pytest dependency)
# --------------------------------------------------------------------------

def _print_result(result: PhaseResult) -> None:
    print(f"\n{'=' * 70}")
    print(f"== {result.phase}  (rc={result.returncode})")
    print("=" * 70)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("----- stderr -----")
        print(result.stderr)


def _standalone_main(argv: list[str]) -> int:
    """Usage:
        TORQ_DUT_RUNTIME_WHEEL=/path/torq_runtime-...-aarch64.whl \\
        TORQ_DUT_KO=/path/syna_npu.ko \\
        python3 dut_deploy.py <examples_root> [demo ...]

    No demo args = the full 12-demo matrix. Known-debt demos are skipped
    with an explicit note (models are still pushed).
    """
    if not argv:
        print(__doc__)
        return 2
    examples_root = Path(argv[0])
    demos = argv[1:] or None

    if not (examples_root / "setup_demos.py").exists():
        print(f"FATAL: {examples_root}/setup_demos.py not found - not a torq-examples checkout?")
        return 1
    if not os.getenv("TORQ_DUT_RUNTIME_WHEEL", "").strip():
        print("FATAL: set TORQ_DUT_RUNTIME_WHEEL (aarch64 torq-runtime wheel)")
        return 1
    if not os.getenv("TORQ_DUT_KO", "").strip():
        print("FATAL: set TORQ_DUT_KO (path to syna_npu.ko)")
        return 1

    runner = DutDeployRunner(examples_root, demos)
    print("== standalone DUT deploy + infer debug ==")
    print(f"   examples : {runner.examples_root}")
    print(f"   demos    : {', '.join(runner.demos)}")
    print(f"   wheel    : {runner.wheel}")
    print(f"   ko       : {runner.ko}")
    print(f"   remote   : {runner.remote_root}")

    try:
        runner.acquire_board()
    except DutDeployError as exc:
        print(f"FATAL: {exc}")
        return 1
    print(f"   serial   : {runner.serial}  (via suite board pool)")

    failed = False
    deploy_phases = (
        ("connectivity", runner.phase_connectivity),
        ("prepare-workspace", runner.phase_prepare_workspace),
        ("push-models", runner.phase_push_models),
        ("ko-swap", runner.phase_ko_swap),
        ("wheel-install", runner.phase_wheel_install),
    )
    try:
        for name, fn in deploy_phases:
            try:
                result = fn()
            except DutDeployError as exc:
                print(f"\nFATAL in phase {name}: {exc}")
                return 1
            result.phase = name
            _print_result(result)
            runner._write_log(result)
            if not result.passed:
                print(f"\n!! phase {name} failed - DUT left in current state.")
                print(f"   inspect: adb -s {runner.serial} shell")
                return 1

        for demo in runner.demos:
            try:
                result = runner.phase_infer(demo)
            except DutDeployError as exc:
                print(f"\nFATAL in infer {demo}: {exc}")
                failed = True
                break
            _print_result(result)
            runner._write_log(result)
            if not result.passed:
                failed = True
                print(f"\n!! infer {demo} failed - continuing with remaining demos")

        print("\n---------------- profiling ----------------")
        for demo in runner.demos:
            try:
                result = runner.phase_profile(demo)
            except DutDeployError as exc:
                print(f"\nFATAL in profile {demo}: {exc}")
                failed = True
                break
            _print_result(result)
            runner._write_log(result)
            if not result.passed:
                failed = True
                print(f"\n!! profile {demo} failed - continuing with remaining demos")
    finally:
        runner.release_board()

    if not failed:
        print("\n>> DUT DEPLOY + INFER + PROFILE MATRIX VERIFIED")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys
    sys.exit(_standalone_main(sys.argv[1:]))
