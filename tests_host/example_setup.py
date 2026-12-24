"""Shared host preparation and DUT deployment fixtures for example tests."""

from __future__ import annotations

from datetime import datetime, timezone
from collections.abc import Iterator
import json
import os
from pathlib import Path
import tempfile
import time

import pytest

from tests_host.demo_registry import REPO_ROOT, demo_model_cases, demo_registry
from tests_host.host_converter import HostSetupError, HostSetupRunner
from tests_host.board_control import BoardControlError
from tests_host.dut_deploy import DutDeployError, DutDeployRunner
from tests_host.dut_power_cycle import dut_power_cycle_enabled

REGISTRY = demo_registry()
MODEL_CASES = demo_model_cases()

@pytest.fixture(scope="session")
def host_setup(dut_ready: None) -> Iterator[HostSetupRunner]:
    runner = HostSetupRunner(examples_root=REPO_ROOT, log_dir=REPO_ROOT / "logs")
    setup_started_at = datetime.now(timezone.utc)
    setup_started = time.perf_counter()
    print(
        f"[host_setup] setup started at {setup_started_at.isoformat(timespec='seconds')}",
        flush=True,
    )
    print(
        f"[host_setup] initialized current Python environment at "
        f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} "
        f"(elapsed: {time.perf_counter() - setup_started:.1f}s)",
        flush=True,
    )
    cache_root = Path(os.environ.get("TORQ_MODEL_CACHE_DIR") or Path.home() / ".cache" / "torq-examples")
    with tempfile.TemporaryDirectory(prefix="torq-examples-models-") as temporary:
        runner.configure_model_cache(cache_root, Path(temporary))
        yield runner


def check_host_environment(host_setup: HostSetupRunner) -> None:
    """Host environment and required Torq APIs are available."""
    setup_started_at = datetime.now(timezone.utc)
    setup_started = time.perf_counter()
    result = host_setup.setup_environment()
    assert "Torq board and remote APIs: available" in result.stdout
    assert "host environment ready" in result.stdout
    print(
        "[host_setup] environment setup completed at "
        f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} "
        f"(started: {setup_started_at.isoformat(timespec='seconds')}, "
        f"elapsed: {time.perf_counter() - setup_started:.1f}s)",
        flush=True,
    )


def prepare_model(host_setup: HostSetupRunner, model_case) -> None:
    """Prepare models, pinning downloads to TORQ_MODEL_VERSION when set."""
    demo = model_case.demo_name
    model_started_at = datetime.now(timezone.utc)
    model_started = time.perf_counter()
    print(
        f"\n[host_setup] Starting {model_case.case_id}: "
        f"test_mode={host_setup.test_mode}, repo_id={model_case.repo_id}",
        flush=True,
    )
    spec = REGISTRY[demo]
    try:
        model_dir, version = host_setup.prepare_model_directory(
            demo, model_case.model_name, model_case.repo_id,
        )
        options = {}
        if host_setup.cache_root is not None:
            options["models_base"] = model_dir.parent.parent
            options["temporary_cache"] = version is None
        if len(spec.setup_model_repositories) > 1:
            result = host_setup.setup_demo(
                demo, spec.app_dir, model_name=model_case.model_name, **options
            )
        else:
            result = host_setup.setup_demo(demo, spec.app_dir, **options)
    except HostSetupError as exc:
        print(f"[host_setup] FAILED {model_case.case_id}: {exc}", flush=True)
        raise
    if not result.passed:
        message = (
            f"host setup for model '{model_case.case_id}' failed rc={result.returncode}\n"
            f"stdout tail:\n{result.stdout[-2000:]}\n"
            f"stderr tail:\n{result.stderr[-2000:]}"
        )
        print(f"[host_setup] FAILED {model_case.case_id}: {message}", flush=True)
        raise AssertionError(message)

    assert model_dir.is_dir() and any(model_dir.rglob("*")), (
        f"[model check] {model_case.case_id}: missing or empty model dir: {model_dir}"
    )
    if host_setup.cache_root is not None and version is not None:
        manifest_path = model_dir / ".manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HostSetupError(f"Cannot verify model version in {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise HostSetupError(f"Invalid model manifest in {manifest_path}")
        if manifest.get("version") != version:
            raise HostSetupError(
                f"Model version mismatch for {model_case.repo_id}: expected {version}, "
                f"manifest records {manifest.get('version')!r} in {manifest_path}"
            )
    elif host_setup.cache_root is not None:
        manifest_path = model_dir / ".manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise HostSetupError(f"Cannot verify model version in {manifest_path}: {exc}") from exc
            if not isinstance(manifest, dict):
                raise HostSetupError(f"Invalid model manifest in {manifest_path}")
            actual_version = manifest.get("version")
            if actual_version and str(actual_version).lower() not in {"head", "main", "master"}:
                raise HostSetupError(
                    f"Model {model_case.repo_id} was classified as HEAD but manifest "
                    f"records version {actual_version!r} in {manifest_path}"
                )
    print(
        f"[host_setup] Completed {model_case.case_id}: "
        f"model directory check passed for {model_dir}",
        flush=True,
    )
    print(
        f"[host_setup] model setup timing for {model_case.case_id}: "
        f"started={model_started_at.isoformat(timespec='seconds')}, "
        f"completed={datetime.now(timezone.utc).isoformat(timespec='seconds')}, "
        f"elapsed={time.perf_counter() - model_started:.1f}s",
        flush=True,
    )


def selected_demos(request: pytest.FixtureRequest) -> list[str]:
    demos = {
        demo
        for item in request.session.items
        if isinstance(
            demo := getattr(getattr(item, "callspec", None), "params", {}).get("demo_name"),
            str,
        )
    }
    if not demos or not demos.issubset(REGISTRY):
        raise pytest.UsageError("Example fixtures require selected test_example[demo] cases")
    return sorted(demos)


@pytest.fixture(scope="session")
def prepared_models(
    host_setup: HostSetupRunner, request: pytest.FixtureRequest,
) -> dict[str, str]:
    """Prepare only selected demos; retain individual failures for their cases."""
    check_host_environment(host_setup)
    demos = selected_demos(request)
    results: dict[str, str] = {}
    for model_case in MODEL_CASES:
        if model_case.demo_name not in demos:
            continue
        try:
            prepare_model(host_setup, model_case)
        except (HostSetupError, AssertionError) as exc:
            results[model_case.case_id] = str(exc)
        else:
            results[model_case.case_id] = ""
    return results


@pytest.fixture(scope="session")
def dut_board(
    dut_ready: None, request: pytest.FixtureRequest, prepared_models: dict[str, str],
    host_setup: HostSetupRunner,
) -> Iterator[DutDeployRunner]:
    """Hold only a test lease, after host models have been prepared."""
    missing = [
        name for name in ("TORQ_DUT_RUNTIME_WHEEL", "TORQ_DUT_KO")
        if not os.environ.get(name, "").strip()
    ]
    if missing:
        pytest.fail(f"DUT deploy inputs missing: {', '.join(missing)}")
    try:
        runner = DutDeployRunner(
            REPO_ROOT, demos=selected_demos(request),
            board_control_file=request.config.getoption("--torq-bench-control-file", default=None),
        )
        runner.model_dirs = host_setup.model_dirs
        runner.use_prepared_model_dirs = True
        runner.acquire_board()
    except (DutDeployError, BoardControlError) as exc:
        pytest.fail(f"DUT not available: {exc}")
    try:
        power_target = os.environ.get("TORQ_DUT_SERIAL", "").strip()
        if dut_power_cycle_enabled() and runner.serial != power_target:
            pytest.fail(
                f"Locked DUT {runner.serial!r} does not match the Netbooter "
                f"target {power_target!r}"
            )
        yield runner
    finally:
        runner.release_board()


def deploy_dut(runner: DutDeployRunner) -> None:
    """Prepare shared software once; each demo uploads its own models later."""
    for name, action in (
        ("connectivity", runner.phase_connectivity),
        ("workspace prep", runner.phase_prepare_workspace),
        ("ko swap", runner.phase_ko_swap),
        ("ARM wheel install", runner.phase_wheel_install),
    ):
        try:
            result = action()
        except DutDeployError as exc:
            raise DutDeployError(f"phase '{name}' aborted: {exc}") from exc
        result.phase = name
        runner._write_log(result)
        if not result.passed:
            raise DutDeployError(
                f"phase '{name}' failed rc={result.returncode}\n"
                f"stdout tail:\n{result.stdout[-2000:]}\n"
                f"stderr tail:\n{result.stderr[-2000:]}"
            )


@pytest.fixture(scope="session")
def dut_deploy(dut_board: DutDeployRunner) -> DutDeployRunner:
    deploy_dut(dut_board)
    return dut_board
