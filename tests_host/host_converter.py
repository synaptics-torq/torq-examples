"""Run host-side demo setup in the same environment as pytest.

Configuration (environment variables):
    TORQ_TEST_MODE       "release" (default): download the configured release
                         models from HF.
                         "dev": download pre-compiled models from HF using
                         TORQ_MODEL_VERSION; model compilation is not run.
    TORQ_MODEL_VERSION   model release to use in dev mode (required).
    TORQ_MODEL_CACHE_DIR persistent cache root for versioned models.

The host environment must be prepared before pytest is run. This module checks
the interpreter, system tools, Torq APIs, and examples requirements; it never
installs packages or starts Docker. The test session selects a model directory
for each repository and passes it to setup and DUT deployment.
"""

from __future__ import annotations

import ast
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from urllib.parse import quote


class HostSetupError(RuntimeError):
    pass


@dataclass
class SetupResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def passed(self) -> bool:
        return self.returncode == 0


class HostSetupRunner:
    """Runs host-side demo setup in the active pytest environment."""

    def __init__(self, examples_root: Path, log_dir: Path | None = None):
        self.examples_root = Path(examples_root).resolve()
        self.log_dir = Path(log_dir) if log_dir else self.examples_root / "logs"
        self.test_mode = os.getenv("TORQ_TEST_MODE", "release").strip().lower()
        self.model_version = os.getenv("TORQ_MODEL_VERSION", "").strip()
        self.python = sys.executable
        self.cache_root: Path | None = None
        self.temporary_models: Path | None = None
        self.model_dirs: dict[str, Path] = {}

    def configure_model_cache(self, cache_root: Path, temporary_models: Path) -> None:
        self.cache_root = cache_root.resolve()
        if self.cache_root == Path(self.cache_root.anchor):
            raise HostSetupError(f"Refusing to use filesystem root as model cache: {self.cache_root}")
        self.temporary_models = temporary_models.resolve()

    def _accepts_model_version(self, demo: str) -> bool:
        from tests_host.demo_registry import _dispatch_branches

        source = self.examples_root / "setup_demos.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        dispatcher = next(
            (node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name == "setup_demo"),
            None,
        )
        if dispatcher is None:
            raise HostSetupError(f"Cannot find setup_demo in {source}")
        branch = next(
            (body for name, body in _dispatch_branches(dispatcher) if name == demo),
            None,
        )
        if branch is None:
            raise HostSetupError(f"Cannot find setup dispatch for {demo} in {source}")
        return any(
            isinstance(node, ast.keyword) and node.arg == "model_version"
            and isinstance(node.value, ast.Name) and node.value.id == "model_version"
            for statement in branch for node in ast.walk(statement)
        )

    def _cache_version(self, demo: str, model_name: str, repo_id: str) -> str | None:
        if not self._accepts_model_version(demo):
            return None
        if not self.model_version and model_name == repo_id:
            return None
        if self.model_version.lower() in {"head", "main", "master"}:
            return None
        script = (
            "import json, sys; from utils.version import resolve_model_version; "
            "repo, version, builtin = sys.argv[1:]; "
            "print(json.dumps(resolve_model_version(repo, version or None, "
            "builtin_repos={repo} if builtin == '1' else set())))"
        )
        try:
            result = subprocess.run(
                [self.python, "-c", script, repo_id, self.model_version, "1"],
                cwd=self.examples_root, capture_output=True, text=True,
                timeout=120, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HostSetupError(f"Could not resolve model version for {repo_id}: {exc}") from exc
        if result.returncode:
            raise HostSetupError(
                f"Could not resolve model version for {repo_id}: {result.stderr.strip()}"
            )
        try:
            version = json.loads(result.stdout)
        except ValueError as exc:
            raise HostSetupError(f"Invalid model version response for {repo_id}: {result.stdout}") from exc
        if not isinstance(version, str) or not version.strip():
            raise HostSetupError(f"Invalid model version for {repo_id}: {version!r}")
        return version

    def prepare_model_directory(self, demo: str, model_name: str, repo_id: str) -> tuple[Path, str | None]:
        if self.cache_root is None or self.temporary_models is None:
            return self.examples_root / "models" / repo_id, None
        parts = repo_id.split("/")
        if len(parts) != 2 or any(not part or part in {".", ".."} or "\\" in part for part in parts):
            raise HostSetupError(f"Invalid model repository ID: {repo_id!r}")
        version = self._cache_version(demo, model_name, repo_id)
        if version is None:
            base = self.temporary_models / "models"
            print(f"[model cache] {repo_id}: HEAD uses temporary directory {base / repo_id}", flush=True)
        else:
            component = quote(version, safe="")
            if component in {".", ".."}:
                raise HostSetupError(f"Invalid model version for cache path: {version!r}")
            base = self.cache_root / component / "models"
            model_dir = base / repo_id
            if model_dir.is_dir():
                print(f"[model cache] {repo_id}: checking existing cache {model_dir}", flush=True)
            else:
                print(f"[model cache] {repo_id}: cache not found at {model_dir}; downloading", flush=True)
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HostSetupError(f"Could not create model directory {base}: {exc}") from exc
        model_dir = base / repo_id
        self.model_dirs[repo_id] = model_dir
        return model_dir, version

    @staticmethod
    def _requirement_packages(requirements_path: Path) -> list[str]:
        packages = []
        for line in requirements_path.read_text(encoding="utf-8").splitlines():
            requirement = line.partition("#")[0].strip()
            if not requirement or requirement.startswith(("-", ".", "/")) or "://" in requirement:
                continue
            package = re.split(r"[<>=!~;\[\s]", requirement, maxsplit=1)[0].strip()
            if package:
                packages.append(package)
        return packages

    def _check_requirements(self, requirements_path: Path) -> None:
        if not requirements_path.is_file():
            return
        missing = []
        for package in self._requirement_packages(requirements_path):
            try:
                importlib_metadata.distribution(package)
            except importlib_metadata.PackageNotFoundError:
                missing.append(package)
        if missing:
            packages = ", ".join(sorted(set(missing)))
            install_command = (
                f"{shlex.quote(self.python)} -m pip install -r "
                f"{shlex.quote(str(requirements_path))}"
            )
            raise HostSetupError(
                f"Missing packages required by {requirements_path}: {packages}. "
                f"Install them in the pytest Python environment with: {install_command}"
            )

    def _check_host_runtime(self) -> list[str]:
        errors = []
        if sys.platform != "linux":
            errors.append(f"Linux is required (detected {sys.platform})")
        if sys.version_info[:2] != (3, 12):
            errors.append(
                f"Python 3.12 is required (detected {platform.python_version()} at {self.python})"
            )
        if platform.machine().lower() not in {"x86_64", "amd64"}:
            errors.append(
                f"an x86_64 host is required (detected {platform.machine()})"
            )
        libc_name, libc_version = platform.libc_ver()
        try:
            libc_parts = tuple(int(part) for part in libc_version.split(".")[:2])
        except ValueError:
            libc_parts = ()
        if libc_name != "glibc" or libc_parts < (2, 39):
            errors.append(
                "glibc 2.39 or newer is required for the host compiler wheel "
                f"(detected {libc_name or 'unknown'} {libc_version or 'unknown'})"
            )
        missing_tools = [name for name in ("bash", "tar", "adb") if shutil.which(name) is None]
        if missing_tools:
            errors.append("Required host commands not found: " + ", ".join(missing_tools))
        return errors

    def _check_torq_apis(self) -> None:
        try:
            from torq.lab.pipeline.remote import (  # noqa: F401
                RemoteCommandError, RemoteCommandRunner, remote_command_runner_factory,
            )
            from torq.lab.boards import (  # noqa: F401
                LocalAdbBoardsControl, create_boards_control,
            )
            if os.getenv("TORQ_DUT_POWER_CYCLE", "1").strip() != "0":
                from torq.lab.burn import (  # noqa: F401
                    NetBooterError, netbooter_ac_cycle_and_wait_for_adb,
                )
        except ImportError as exc:
            raise HostSetupError(
                "The installed torq-compiler wheel does not provide the required "
                "torq.lab board/remote APIs. Install a compatible host compiler "
                f"wheel into {self.python} or set PYTHONPATH to its python/ directory: {exc}"
            ) from exc

    def _exec(self, script: str) -> SetupResult:
        try:
            proc = subprocess.run(
                ["bash", "-c", script],
                cwd=self.examples_root,
                capture_output=True,
                text=True,
                timeout=7200,
                check=False,
            )
        except FileNotFoundError as exc:
            raise HostSetupError("Required host command not found: bash") from exc
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            raise HostSetupError(
                "Host model setup command timed out after 7200s\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            ) from exc
        return SetupResult(proc.returncode, proc.stdout, proc.stderr)

    # -------------------------------------------------------- environment
    def setup_environment(self) -> SetupResult:
        """Validate the active interpreter and prerequisites without installing anything."""
        errors = self._check_host_runtime()
        if errors:
            raise HostSetupError(
                "Host environment is not ready:\n- " + "\n- ".join(errors)
            )
        self._check_requirements(self.examples_root / "requirements.txt")
        self._check_torq_apis()
        result = SetupResult(
            0,
            stdout=(
                f"Python: {platform.python_version()} ({self.python})\n"
                "Host environment: current pytest environment; no Docker used\n"
                "Torq board and remote APIs: available\n"
                "host environment ready\n"
            ),
        )
        self._write_log("host_setup_environment", result)
        return result

    # ------------------------------------------------------------ demos
    def _demo_script(self, setup_command: str) -> str:
        return f"""
            set -euo pipefail
            run_stage() {{
                local stage="$1"
                local status=0
                local TIMEFORMAT="[host_setup] stage=$stage elapsed=%3Rs"
                printf '[host_setup] stage=%s started=%s\\n' \
                    "$stage" "$(date -u +%FT%TZ)" >&2
                time bash -euo pipefail -c "$2" || status=$?
                printf '[host_setup] stage=%s exit_code=%s\\n' "$stage" "$status" >&2
                return "$status"
            }}
            run_stage model_setup {shlex.quote(setup_command)}
        """

    def setup_demo(
        self, demo: str, app_dir: str = "", expected_model_dir: str = "",
        *, model_name: str | None = None, models_base: Path | None = None,
        temporary_cache: bool = False,
    ) -> SetupResult:
        """Run setup_demos.py for one demo in the active Python environment.

        app_dir: demo app directory (relative to the examples root); its
        requirements.txt is checked before running setup.
        expected_model_dir: when given, the model directory
            <root>/models/<expected_model_dir> must exist non-empty afterwards.
        model_name: select one model via the demo's setup_demo.py CLI instead
            of preparing all default models via setup_demos.py.
        """
        if self.test_mode == "dev" and not self.model_version:
            raise HostSetupError(
                "dev mode requires TORQ_MODEL_VERSION to pin the HF model release"
            )

        if app_dir:
            app_req = self.examples_root / app_dir / "requirements.txt"
            if app_req.exists():
                self._check_requirements(app_req)
        model_version_arg = (
            f" --model-version {shlex.quote(self.model_version)}"
            if self.model_version
            else ""
        )
        python = shlex.quote(self.python)
        setup_command = f"{python} setup_demos.py {shlex.quote(demo)}{model_version_arg}"
        log_stem = f"{demo}_host_setup"
        if model_name is not None:
            if not app_dir:
                raise HostSetupError("per-model setup requires the demo app directory")
            setup_command = (
                f"{python} -c 'from setup_demos import install; install()' && "
                f"{python} {shlex.quote(app_dir + '/setup_demo.py')} "
                f"{shlex.quote(model_name)}{model_version_arg}"
            )
            log_stem = f"{demo}_{Path(model_name).name}_host_setup"
        if models_base is not None:
            environment = f"export MODELS={shlex.quote(str(models_base))}; "
            if temporary_cache:
                environment += (
                    f"export HF_HUB_CACHE={shlex.quote(str(models_base.parent / 'hf-hub'))}; "
                    f"export HF_XET_CACHE={shlex.quote(str(models_base.parent / 'hf-xet'))}; "
                )
            setup_command = environment + setup_command
        script = self._demo_script(setup_command)
        result = self._exec(script)
        for line in result.stderr.splitlines():
            if line.startswith("[host_setup] stage="):
                print(f"[host_setup] {log_stem}: {line[len('[host_setup] '):]}", flush=True)
        self._write_log(log_stem, result)
        if not result.passed:
            return result
        if expected_model_dir:
            model_dir = self.examples_root / "models" / expected_model_dir
            if not model_dir.is_dir() or not any(model_dir.rglob("*")):
                result.returncode = 1
                result.stderr += f"\n[model check] missing or empty model dir: {model_dir}"
        return result

    # --------------------------------------------------------------- logs
    def _write_log(self, stem: str, result: SetupResult) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / f"{stem}.log").write_text(
                f"returncode: {result.returncode}\n\n"
                f"----- stdout -----\n{result.stdout}\n"
                f"----- stderr -----\n{result.stderr}\n",
                encoding="utf-8",
            )
        except OSError:
            pass


# --------------------------------------------------------------------------
# Standalone debug driver (no tests_host / pytest dependency)
# --------------------------------------------------------------------------

def _print_result(title: str, result: SetupResult) -> None:
    print(f"\n{'=' * 70}")
    print(f"== {title}  (rc={result.returncode})")
    print("=" * 70)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("----- stderr -----")
        print(result.stderr)


def _standalone_main(argv: list[str]) -> int:
    """Usage:
        TORQ_TEST_MODE=dev TORQ_MODEL_VERSION=v2.3.0 python3 host_converter.py <examples_root> [demo ...]

    Validates the current environment and runs model setup directly.
    """
    if not argv:
        print(__doc__)
        return 2
    examples_root = Path(argv[0]).resolve()
    demos = argv[1:] or ["gemma3"]
    if not (examples_root / "setup_demos.py").exists():
        print(f"FATAL: {examples_root}/setup_demos.py not found - not a torq-examples checkout?")
        return 1

    runner = HostSetupRunner(examples_root=examples_root)
    print("== standalone host-setup debug ==")
    print(f"   examples : {examples_root}")
    print(f"   python   : {runner.python}")
    print(f"   test mode: {runner.test_mode}")
    print(f"   model version: {runner.model_version or '(examples default)'}")
    print(f"   demos    : {', '.join(demos)}")

    failed = False
    try:
        env = runner.setup_environment()
        _print_result("environment", env)
        if not env.passed:
            failed = True
        else:
            for demo in demos:
                app_dir = demo if (examples_root / demo / "requirements.txt").exists() else ""
                res = runner.setup_demo(demo, app_dir)  # no strict model check in debug mode
                _print_result(f"setup_demo {demo}", res)
                if not res.passed:
                    failed = True
    finally:
        if failed:
            print("\nHost setup failed; see the error and per-demo logs above.")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys
    sys.exit(_standalone_main(sys.argv[1:]))
