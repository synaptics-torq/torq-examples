"""One end-to-end pytest result per demo, with per-model stage details."""

from __future__ import annotations

from collections.abc import Callable
import json

import pytest

from tests_host.dut_deploy import DEMO_SPECS, DutDeployError, DutDeployRunner, PhaseResult
from tests_host.example_setup import (
    MODEL_CASES, REGISTRY, dut_board, dut_deploy, host_setup, prepared_models,
)


@pytest.mark.parametrize("demo_name", sorted(REGISTRY))
def test_example(
    demo_name: str, prepared_models: dict[str, str],
    dut_deploy: DutDeployRunner, request: pytest.FixtureRequest,
) -> None:
    """Run every model of a demo and report failures together, without short-circuiting."""
    stages: list[dict[str, str]] = []
    failures: list[str] = []
    known_debt = DEMO_SPECS[demo_name]["builder"] is None

    def run_phase(
        phase: str, case_id: str, action: Callable[[], PhaseResult],
    ) -> bool:
        try:
            result = action()
        except DutDeployError as exc:
            error = str(exc)
        else:
            dut_deploy._write_log(result)
            error = "" if result.passed else (
                f"rc={result.returncode}\nstdout tail:\n{result.stdout[-2000:]}\n"
                f"stderr tail:\n{result.stderr[-2000:]}"
            )
        status = "FAIL" if error else "PASS"
        if phase == "infer" and known_debt and not error:
            status = "SKIP"
        stages.append({"phase": phase, "case_id": case_id, "status": status, "error": error})
        if error:
            failures.append(f"{phase} {case_id}: {error}")
        return not error

    try:
        for case in MODEL_CASES:
            if case.demo_name != demo_name:
                continue
            error = prepared_models[case.case_id]
            stages.append({
                "phase": "host", "case_id": case.case_id,
                "status": "FAIL" if error else "PASS", "error": error,
            })
            if error:
                failures.append(f"host {case.case_id}: {error}")
                uploaded = False
            else:
                uploaded = run_phase(
                    "upload", case.case_id,
                    lambda: dut_deploy.phase_push_models(demo_name, case.repo_id),
                )
            if not uploaded:
                for phase in ("infer", "profile"):
                    stages.append({"phase": phase, "case_id": case.case_id, "status": "NOT RUN"})
                continue
            run_phase("infer", case.case_id, lambda: dut_deploy.phase_infer(demo_name, case.repo_id))
            run_phase("profile", case.case_id, lambda: dut_deploy.phase_profile(demo_name, case.repo_id))
        if failures:
            pytest.fail("\n\n".join(failures))
        if known_debt:
            pytest.skip(f"known debt: {DEMO_SPECS[demo_name].get('debt', 'no command builder')}")
    finally:
        request.node.user_properties.append(("example_stages", json.dumps(stages)))
