#!/usr/bin/env python3
"""Generate one TorqExamples-style HTML report from JUnit XML and profile data."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


PROFILE_METRICS = (
    "Avg CPU usage",
    "Avg DRAM footprint",
    "Avg NPU usage",
    "Avg inference time",
    "Avg memory usage",
    "Peak DRAM footprint",
    "Peak memory usage",
)


def _testcase_status(testcase: ET.Element) -> str:
    if testcase.find("failure") is not None or testcase.find("error") is not None:
        return "FAIL"
    if testcase.find("skipped") is not None:
        return "SKIP"
    return "PASS"


def _profile_records_from_property(testcase: ET.Element) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    properties = testcase.find("properties")
    if properties is None:
        return records

    for prop in properties.findall("property"):
        if prop.get("name") != "profile_metrics":
            continue
        raw_value = prop.get("value") or prop.text or ""
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            records.extend(record for record in parsed if isinstance(record, dict))
    return records


def _case_id(test_name: str) -> str:
    """Return the pytest parameter ID enclosed in the testcase name."""
    if "[" not in test_name or not test_name.endswith("]"):
        return ""
    return test_name.rsplit("[", 1)[1][:-1]


def _example_stages_from_property(testcase: ET.Element) -> list[dict[str, str]]:
    for prop in testcase.findall("./properties/property"):
        if prop.get("name") != "example_stages":
            continue
        parsed = json.loads(prop.get("value") or prop.text or "")
        if not isinstance(parsed, list) or not all(
            isinstance(stage, dict)
            and all(isinstance(value, str) for value in stage.values())
            and stage.get("phase") in {"host", "upload", "infer", "profile"}
            and stage.get("status") in {"PASS", "FAIL", "SKIP", "NOT RUN"}
            and stage.get("case_id")
            for stage in parsed
        ):
            raise ValueError(f"Invalid example_stages for {testcase.get('name')}")
        return parsed
    return []


def _model_versions_from_property(
    testcase: ET.Element,
) -> dict[str, dict[str, str]]:
    """Map pytest model case IDs to version records embedded in JUnit."""
    properties = testcase.find("properties")
    if properties is None:
        return {}

    test_case_id = _case_id(testcase.get("name") or "")
    for prop in properties.findall("property"):
        if prop.get("name") != "model_versions":
            continue
        raw_value = prop.get("value") or prop.text or ""
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            return {}
        if not isinstance(parsed, dict):
            return {}

        demo_name = ""
        for record in parsed.values():
            if not isinstance(record, dict):
                continue
            repo_name = Path(str(record.get("repo_id") or "")).name
            suffix = f"_{repo_name}"
            if repo_name and test_case_id.endswith(suffix):
                demo_name = test_case_id[:-len(suffix)]
                break
        if not demo_name:
            return {}
        return _normalize_model_versions({demo_name: parsed})
    return {}


def _normalize_model_versions(parsed: object) -> dict[str, dict[str, str]]:
    """Normalize nested setup version records into a case-ID lookup."""
    if not isinstance(parsed, dict):
        return {}
    normalized: dict[str, dict[str, str]] = {}
    for demo_name, model_records in parsed.items():
        if not isinstance(model_records, dict):
            continue
        for record in model_records.values():
            if not isinstance(record, dict):
                continue
            repo_name = Path(str(record.get("repo_id") or "")).name
            if not repo_name:
                continue
            version = record.get("resolved_version") or record.get("version") or ""
            revision = record.get("revision") or ""
            normalized[f"{demo_name}_{repo_name}"] = {
                "version": str(version),
                "revision": str(revision),
            }
    return normalized


def parse_junit(
    junit_path: Path,
) -> tuple[
    list[tuple[str, str, float]],
    list[dict[str, Any]],
    dict[str, str],
    dict[str, dict[str, str]],
]:
    """Read testcase results, profiling records, and prepare metadata."""
    if not junit_path.exists():
        raise FileNotFoundError(f"JUnit XML report not found: {junit_path}")

    root = ET.parse(junit_path).getroot()
    tests: list[tuple[str, str, float]] = []
    profile_records: list[dict[str, Any]] = []
    metadata: dict[str, str] = {}
    model_versions: dict[str, dict[str, str]] = {}
    for testcase in root.findall(".//testcase"):
        name = testcase.get("name") or ""
        try:
            duration = float(testcase.get("time") or 0.0)
        except ValueError:
            duration = 0.0
        tests.append((name, _testcase_status(testcase), duration))
        profile_records.extend(_profile_records_from_property(testcase))
        model_versions.update(_model_versions_from_property(testcase))
        properties = testcase.find("properties")
        if properties is not None:
            for prop in properties.findall("property"):
                prop_name = prop.get("name") or ""
                if prop_name not in {"torq_examples_commit", "dut_sdk_version"}:
                    continue
                prop_value = prop.get("value") or prop.text or ""
                if prop_value:
                    metadata[prop_name] = prop_value
    return tests, profile_records, metadata, model_versions


def load_prepare_metadata(profile_dir: Path) -> dict[str, str]:
    """Load prepare metadata when JUnit properties are unavailable."""
    metadata_path = profile_dir / "prepare_metadata.json"
    try:
        parsed = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        key: str(value)
        for key, value in parsed.items()
        if key in {"torq_examples_commit", "dut_sdk_version",
                   "torq_runtime_wheel_sha256", "astra_sl_release_sha256",
                   "astra_sl_release_status", "dut_ko_sha256",
                   "dut_ko_source"} and value
    }


def load_model_versions(profile_dir: Path) -> dict[str, dict[str, str]]:
    """Load per-model version records when JUnit properties are unavailable."""
    return _normalize_model_versions(_raw_model_versions(profile_dir))


def load_profile_json(profile_dir: Path) -> list[dict[str, Any]]:
    """Load structured profiling records as a fallback for older JUnit reports."""
    if not profile_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    for profile_path in sorted(profile_dir.glob("*_profile.json")):
        try:
            parsed = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(parsed, list):
            records.extend(record for record in parsed if isinstance(record, dict))
    return records


def load_infer_json(profile_dir: Path) -> list[dict[str, Any]]:
    """Load structured per-model-file inference records ({demo}_infer.json).

    These are authoritative for inference status in the new flow. For debt
    demos the record is a single repo-level "skipped" marker (vmfb=""); for
    ASR the whole model dir is one command (vmfb=""); for the rest each vmfb
    has its own record.
    """
    if not profile_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    for infer_path in sorted(profile_dir.glob("*_infer.json")):
        try:
            parsed = json.loads(infer_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(parsed, list):
            records.extend(record for record in parsed if isinstance(record, dict))
    return records


def _split_case(case_name: str) -> tuple[str, str, str]:
    """Split demo:repo:vmfb (vmfb may be empty -> demo:repo)."""
    parts = str(case_name or "").split(":")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], parts[1], ""
    if len(parts) == 1 and parts[0]:
        return parts[0], "", ""
    return "", "", ""


def _build_infer_index(
    infer_records: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str, str], str], dict[tuple[str, str], list[tuple[str, str]]]]:
    """Index inference records by (demo, repo, vmfb) and by (demo, repo)."""
    by_drv: dict[tuple[str, str, str], str] = {}
    by_dr: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for record in infer_records:
        case_name = str(record.get("case_name") or "")
        demo, repo, vmfb = _split_case(case_name)
        if not demo:
            demo = str(record.get("demo_name") or "")
        if not repo:
            repo = str(record.get("repo") or "")
        if "vmfb" in record:
            vmfb = str(record.get("vmfb") or "")
        if not demo or not repo:
            continue
        status = str(record.get("status") or "pass")
        by_drv[(demo, repo, vmfb)] = status
        by_dr.setdefault((demo, repo), []).append((vmfb, status))
    return by_drv, by_dr


def _infer_status_for(
    record: dict[str, Any],
    by_drv: dict[tuple[str, str, str], str],
    by_dr: dict[tuple[str, str], list[tuple[str, str]]],
) -> str:
    """Map a profile record (demo:repo:vmfb) to its inference status.

    Resolution order:
      1. exact (demo, repo, vmfb) inference record;
      2. a candidate in the same repo whose vmfb matches;
      3. a single whole-dir (vmfb="") candidate in the same repo (ASR / debt);
      4. otherwise "not_run" (e.g. a helper module never inferred standalone).
    """
    case_name = str(record.get("case_name") or record.get("demo_name") or "")
    demo, repo, vmfb = _split_case(case_name)
    if not demo:
        return "not_run"
    status = by_drv.get((demo, repo, vmfb))
    if status:
        return status
    candidates = by_dr.get((demo, repo), [])
    for cand_vmfb, cand_status in candidates:
        if cand_vmfb == vmfb:
            return cand_status
    if len(candidates) == 1 and candidates[0][0] == "":
        return candidates[0][1]
    return "not_run"


def _profile_status(record: dict[str, Any]) -> str:
    """Profile status for one model file; older records have no explicit
    status, in which case the presence of parsed metrics implies pass."""
    status = record.get("status")
    if status:
        return str(status)
    metrics = record.get("metrics")
    return "pass" if isinstance(metrics, dict) and metrics else "fail"


_STATUS_LABELS = {
    "pass": "PASS",
    "fail": "FAIL",
    "skipped": "SKIPPED",
    "missing-metrics": "NO-METRICS",
    "not_run": "NOT RUN",
    "no_model": "NO model file",
}
_STATUS_COLORS = {
    "pass": "#28a745",
    "fail": "#d73a49",
    "skipped": "#6c757d",
    "missing-metrics": "#d73a49",
    "not_run": "#6c757d",
}


def _status_label(status: str) -> str:
    return _STATUS_LABELS.get(status, status.upper())


def _status_color(status: str) -> str:
    return _STATUS_COLORS.get(status, "#6c757d")


_RUN_METRIC_PATTERNS = (
    # "(2587 ms, TTFT: 541 ms, 18.6 tok/s)" and the ASR variant with ", RTF: 0.20"
    re.compile(
        r"\((\d+(?:\.\d+)?) ms, TTFT: (\d+(?:\.\d+)?) ms, (\d+(?:\.\d+)?) tok/s"
        r"(?:, RTF: (\d+(?:\.\d+)?))?\)"
    ),
    # "(TTFT 1311 ms | prompt 78 tok, gen: 104 tok @ 5.8 tok/s)"
    re.compile(
        r"\(TTFT (\d+(?:\.\d+)?) ms \| prompt (\d+) tok, gen: (\d+) tok @ (\d+(?:\.\d+)?) tok/s\)"
    ),
)


def _raw_model_versions(profile_dir: Path) -> dict[str, Any]:
    versions_path = profile_dir / "setup_model_versions.json"
    try:
        parsed = json.loads(versions_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _avg(values: list[float]) -> float:
    return sum(values) / len(values)


def parse_run_metrics(text: str, *, per_frame: bool = False) -> dict[str, float]:
    """Parse runtime measurements; FPS is the inverse of mean frame inference time."""
    samples: dict[str, list[float]] = {}
    for line in text.splitlines():
        match = _RUN_METRIC_PATTERNS[0].search(line)
        if match:
            values = {
                "ms": float(match.group(1)),
                "ttft_ms": float(match.group(2)),
                "tok_s": float(match.group(3)),
            }
            if match.group(4):
                values["rtf"] = float(match.group(4))
        else:
            match = _RUN_METRIC_PATTERNS[1].search(line)
            values = (
                {"ttft_ms": float(match.group(1)), "tok_s": float(match.group(4))}
                if match else {}
            )
        if per_frame:
            timing = re.search(r"^\s*Time:\s*(\d+(?:\.\d+)?)\s*ms\s*$", line)
            if timing:
                values["inference_ms"] = float(timing.group(1))
        for key, value in values.items():
            samples.setdefault(key, []).append(value)
    metrics = {key: _avg(values) for key, values in samples.items()}
    if metrics.get("inference_ms", 0) > 0:
        metrics["fps"] = 1000 / metrics["inference_ms"]
    return metrics


def _format_run_metrics(metrics: dict[str, float]) -> dict[str, str]:
    labels = {
        "ttft_ms": ("TTFT", ".3f", " ms"),
        "tok_s": ("tok/s", ".1f", ""),
        "rtf": ("RTF", ".2f", ""),
        "inference_ms": ("Inference time", ".3f", " ms"),
        "fps": ("FPS", ".2f", ""),
    }
    return {
        label: f"{metrics[key]:{precision}}{unit}"
        for key, (label, precision, unit) in labels.items() if key in metrics
    }


def load_run_metrics(profile_dir: Path) -> dict[str, dict[str, str]]:
    """Load authoritative inference metrics, falling back to historical logs.

    Run logs are named {demo}_{org}_{repo}_run.log while report case IDs are
    {demo}_{repo}; match on both ends so the org segment is irrelevant.
    Values are averaged when a demo emits several metric lines (multi-turn).
    """
    if not profile_dir.exists():
        return {}
    demo_repo_pairs: list[tuple[str, str]] = []
    for demo, models in _raw_model_versions(profile_dir).items():
        if not isinstance(models, dict):
            continue
        for record in models.values():
            if isinstance(record, dict) and record.get("repo_id"):
                demo_repo_pairs.append((str(demo), Path(str(record["repo_id"])).name))

    out: dict[str, dict[str, str]] = {}
    for log_path in sorted(profile_dir.glob("*_run.log")):
        stem = log_path.name[: -len("_run.log")]
        case_id = ""
        for demo, repo_name in demo_repo_pairs:
            if stem.startswith(f"{demo}_") and stem.endswith(f"_{repo_name}"):
                case_id = f"{demo}_{repo_name}"
                break
        if not case_id:
            continue
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        ttfts: list[float] = []
        speeds: list[float] = []
        rtfs: list[float] = []
        for line in text.splitlines():
            m = _RUN_METRIC_PATTERNS[0].search(line)
            if m:
                ttfts.append(float(m.group(2)))
                speeds.append(float(m.group(3)))
                if m.group(4):
                    rtfs.append(float(m.group(4)))
                continue
            m = _RUN_METRIC_PATTERNS[1].search(line)
            if m:
                ttfts.append(float(m.group(1)))
                speeds.append(float(m.group(4)))
        if not ttfts:
            # Run log exists but the demo CLI did not emit any metric line
            # (single-shot demos never do; streaming demos should).
            out[case_id] = {"note": "n/a"}
            continue
        n = len(ttfts)
        suffix = f" (avg of {n})" if n > 1 else ""
        metrics = {
            "TTFT": f"{_avg(ttfts):.0f} ms{suffix}",
            "tok/s": f"{_avg(speeds):.1f}{suffix}",
        }
        if rtfs:
            metrics["RTF"] = f"{_avg(rtfs):.2f}"
        out[case_id] = metrics

    # New flow: per-model-dir infer logs written by dut_deploy.phase_infer
    # (dut_deploy_infer-<demo>__<repo>.log); keyed by {demo}_{repo} to match
    # the test_dut_infer[<case_id>] case ids. Legacy per-demo logs
    # (dut_deploy_infer-<demo>.log) still key by demo name only.
    for log_path in sorted(profile_dir.glob("dut_deploy_infer-*.log")):
        stem = log_path.name[len("dut_deploy_infer-") : -len(".log")]
        if "__" in stem:
            demo_part, repo_part = stem.split("__", 1)
            key = f"{demo_part}_{repo_part}"
        else:
            key = stem
        if key in out:
            continue
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        frame_metrics = parse_run_metrics(
            text, per_frame=stem.split("__", 1)[0] in {
                "object_detection", "pose_estimation", "face_id",
            },
        )
        if "inference_ms" in frame_metrics:
            out[key] = _format_run_metrics(frame_metrics)
            sections = re.split(r"^===== case (.+) =====\s*$", text, flags=re.MULTILINE)
            for case_name, output in zip(sections[1::2], sections[2::2]):
                out[case_name] = _format_run_metrics(
                    parse_run_metrics(output, per_frame=True)
                )
            continue
        ttfts: list[float] = []
        speeds: list[float] = []
        rtfs: list[float] = []
        for line in text.splitlines():
            m = _RUN_METRIC_PATTERNS[0].search(line)
            if m:
                ttfts.append(float(m.group(2)))
                speeds.append(float(m.group(3)))
                if m.group(4):
                    rtfs.append(float(m.group(4)))
                continue
            m = _RUN_METRIC_PATTERNS[1].search(line)
            if m:
                ttfts.append(float(m.group(1)))
                speeds.append(float(m.group(4)))
        if not ttfts:
            continue
        n = len(ttfts)
        suffix = f" (avg of {n})" if n > 1 else ""
        entry = {
            "TTFT": f"{_avg(ttfts):.0f} ms{suffix}",
            "tok/s": f"{_avg(speeds):.1f}{suffix}",
        }
        if rtfs:
            entry["RTF"] = f"{_avg(rtfs):.2f}"
        out[key] = entry
    # Structured inference records take precedence, including empty metrics.
    grouped: dict[str, dict[str, list[float]]] = {}
    for record in load_infer_json(profile_dir):
        if "metrics" not in record:
            continue
        case_name = str(record.get("case_name") or "")
        key = "_".join(case_name.split(":")[:2])
        values = record["metrics"]
        out[case_name] = _format_run_metrics(values)
        group = grouped.setdefault(key, {})
        for metric, value in values.items():
            group.setdefault(metric, []).append(value)
    for key, group in grouped.items():
        out[key] = _format_run_metrics({
            metric: _avg(values) for metric, values in group.items()
        })
        for metric, values in group.items():
            label = {"ttft_ms": "TTFT", "tok_s": "tok/s", "rtf": "RTF", "fps": "FPS"}.get(metric)
            if label and len(values) > 1:
                out[key][label] += f" (avg of {len(values)})"
    frame_cases: dict[str, list[tuple[str, str]]] = {}
    for case_name, metrics in out.items():
        parts = case_name.split(":")
        if len(parts) == 3 and metrics.get("FPS"):
            key = "_".join(parts[:2])
            frame_cases.setdefault(key, []).append((parts[2], metrics["FPS"]))
    for key, cases in frame_cases.items():
        if len(cases) > 1:
            out[key]["FPS"] = "; ".join(f"{vmfb}: {fps}" for vmfb, fps in cases)
    return out


def load_run_metric_gaps(profile_dir: Path) -> list[str]:
    """Case IDs whose run log exists but emits no TTFT/tok/s metric lines."""
    return sorted(cid for cid, m in load_run_metrics(profile_dir).items() if "note" in m)


def load_runtime_version(profile_dir: Path) -> str:
    """Read the torq-runtime version recorded in the DUT pip list log."""
    pip_list_path = profile_dir / "dut_pip_list.log"
    try:
        lines = pip_list_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "torq-runtime":
            return parts[1]
    return ""


def merge_profile_records(*record_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge records while preferring JUnit data and removing duplicate profile cases."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for records in record_groups:
        for record in records:
            key = (
                str(record.get("demo_name", "")),
                str(record.get("case_name", "")),
                str(record.get("model_path", "")),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(record)
    return merged


def build_html(
    tests: list[tuple[str, str, float]],
    profile_records: list[dict[str, Any]],
    metadata: dict[str, str],
    model_versions: dict[str, dict[str, str]],
    run_metrics: dict[str, dict[str, str]],
    runtime_version: str,
    metric_gaps: list[str],
    out_path: Path,
    infer_index: tuple[
        dict[tuple[str, str, str], str],
        dict[tuple[str, str], list[tuple[str, str]]],
    ] | None = None,
    missing_model_cases: set[str] | None = None,
    example_stages: dict[str, list[dict[str, str]]] | None = None,
) -> None:
    """Write run info and separate host, DUT inference, and profiling tables."""
    th_style = "border:1px solid #ccc;padding:8px 10px;text-align:left;background:#f2f2f2"
    td_style = "border:1px solid #ccc;padding:8px 10px;text-align:left"
    table_style = 'border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;margin-bottom:24px"'

    info_values = (
        (
            "Torq Examples Commit",
            metadata.get("torq_examples_commit")
            or os.environ.get("TORQ_EXAMPLES_REF", ""),
        ),
        (
            "DUT SDK Version",
            metadata.get("dut_sdk_version")
            or os.environ.get("SYNA_SDK_REVISION", ""),
        ),
        (
            "Torq Runtime Version",
            runtime_version,
        ),
        (
            "Torq Runtime Wheel SHA-256",
            metadata.get("torq_runtime_wheel_sha256") or "not recorded",
        ),
        (
            "Astra SL Release Status",
            metadata.get("astra_sl_release_status") or "not recorded",
        ),
        (
            "Astra SL Release SHA-256",
            metadata.get("astra_sl_release_sha256") or "not available",
        ),
        (
            "DUT Kernel Module Source",
            metadata.get("dut_ko_source") or "not recorded",
        ),
        (
            "DUT Kernel Module SHA-256",
            metadata.get("dut_ko_sha256") or "not available",
        ),
    )
    info_rows = "".join(
        f'<tr><td style="{td_style}"><strong>{html.escape(label)}</strong></td>'
        f'<td style="{td_style}">{html.escape(value)}</td></tr>'
        for label, value in info_values
    )

    def _display_name(name: str) -> str:
        # The "convert" step currently only downloads pre-compiled models
        # from HuggingFace and validates them (no compilation happens in CI),
        # so report it as "download" to avoid misleading readers.
        return name.replace("test_convert_demo[", "test_download_demo[")

    host_rows: list[str] = []
    dut_rows: list[str] = []
    example_rows: list[str] = []
    profile_tests: dict[str, tuple[str, str]] = {}
    infer_stage_tests: dict[str, str] = {}
    for test_name, status, _duration in tests:
        color = {
            "PASS": "#28a745",
            "FAIL": "#d73a49",
            "SKIP": "#6c757d",
        }[status]
        case_id = _case_id(test_name)
        if test_name.startswith("test_example["):
            example_rows.append(
                f'<tr><td style="{td_style}">{html.escape(test_name)}</td>'
                f'<td style="{td_style};color:{color};font-weight:bold">{status}</td>'
                f'<td style="{td_style}">{_duration:.3f}</td></tr>'
            )
            for stage in (example_stages or {}).get(case_id, []):
                model_case = stage["case_id"]
                phase, stage_status = stage["phase"], stage["status"]
                phase_label = "upload to DUT" if phase == "upload" else phase
                label = f"{test_name} / {model_case} / {phase_label}"
                stage_cells = (
                    f'<tr><td style="{td_style}">{html.escape(label)}</td>'
                    f'<td style="{td_style};color:{_status_color(stage_status.lower())};'
                    f'font-weight:bold">{html.escape(stage_status)}</td>'
                )
                if phase == "host":
                    version = model_versions.get(model_case, {})
                    host_rows.append(
                        stage_cells
                        + f'<td style="{td_style}">{html.escape(version.get("version", ""))}</td>'
                        f'<td style="{td_style}">{html.escape(version.get("revision", ""))}</td></tr>'
                    )
                elif phase in {"upload", "infer"}:
                    metrics = run_metrics.get(model_case, {}) if phase == "infer" else {}
                    if metrics.get("note"):
                        metrics = {"TTFT": metrics["note"]}
                    dut_rows.append(stage_cells + "".join(
                        f'<td style="{td_style}">{html.escape(metrics.get(key, ""))}</td>'
                        for key in ("TTFT", "tok/s", "RTF", "FPS")
                    ) + "</tr>")
                    if phase == "infer":
                        infer_stage_tests[model_case] = stage_status.lower().replace(" ", "_")
                elif phase == "profile":
                    profile_tests[model_case] = (test_name, stage_status)
            continue
        version_record = model_versions.get(case_id, {})
        if not version_record and "[" in test_name:
            # per-demo case ids (test_dut_infer[gemma3]) have no repo segment;
            # fall back to the demo's first model repo record.
            for key, record in model_versions.items():
                if key.startswith(case_id + "_"):
                    version_record = record
                    break
        version = version_record.get("version", "")
        revision = version_record.get("revision", "")
        if test_name.startswith("test_dut_profile["):
            profile_tests[case_id] = (test_name, status)
            continue
        run_record = (
            run_metrics.get(_case_id(test_name), {})
            if test_name.startswith(("test_run_demo[", "test_dut_infer["))
            else {}
        )
        if run_record.get("note"):
            run_record = {"TTFT": run_record["note"]}
        cells = (
            f'<tr><td style="{td_style}">{html.escape(_display_name(test_name))}</td>'
            f'<td style="{td_style};color:{color};font-weight:bold">{status}</td>'
        )
        if test_name.startswith(("test_dut_deploy", "test_dut_infer[", "test_run_demo[")):
            dut_rows.append(
                cells
                + f'<td style="{td_style}">{html.escape(run_record.get("TTFT", ""))}</td>'
                f'<td style="{td_style}">{html.escape(run_record.get("tok/s", ""))}</td>'
                f'<td style="{td_style}">{html.escape(run_record.get("RTF", ""))}</td>'
                f'<td style="{td_style}">{html.escape(run_record.get("FPS", ""))}</td></tr>'
            )
        else:
            host_rows.append(
                cells + f'<td style="{td_style}">{html.escape(version)}</td>'
                f'<td style="{td_style}">{html.escape(revision)}</td></tr>'
            )
    if not host_rows:
        host_rows.append(f'<tr><td style="{td_style}" colspan="4">No host setup cases found</td></tr>')
    if not dut_rows:
        dut_rows.append(f'<tr><td style="{td_style}" colspan="6">No deployment or inference cases found</td></tr>')
    if metric_gaps:
        gap_list = ", ".join(html.escape(g) for g in metric_gaps)
        dut_rows.append(
            f'<tr><td style="{td_style}" colspan="6">'
            f'<em>Note: "n/a" in the TTFT/Throughput columns means the demo CLI does not '
            f'emit these metrics: {gap_list}. For moonshine_streaming, metric printing is '
            f'to be added on the demo side.</em></td></tr>'
        )
    host_header = "".join(
        f'<th style="{th_style}">{html.escape(h)}</th>'
        for h in (
            "Demo / Model / Stage" if example_rows else "TestCase Name",
            "Stage Result" if example_rows else "TestCase Result",
            "VERSION",
            "Hugging Face commit (revision)",
        )
    )
    dut_header = "".join(
        f'<th style="{th_style}">{html.escape(h)}</th>'
        for h in (
            "Demo / Model / Stage" if example_rows else "TestCase Name",
            "Stage Result" if example_rows else "TestCase Result",
            "TTFT",
            "Throughput (tok/s)",
            "RTF",
            "FPS (derived)",
        )
    )

    by_drv, by_dr = infer_index if infer_index else ({}, {})

    profile_rows: list[str] = []
    infer_counts: dict[str, int] = {}
    profile_counts: dict[str, int] = {}
    represented_cases: set[str] = set()
    for record in profile_records:
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            continue
        demo_label = str(
            record.get("case_name")
            or record.get("demo_name")
            or record.get("model_path")
            or ""
        ).replace(":", ".")
        infer_status = _infer_status_for(record, by_drv, by_dr)
        prof_status = _profile_status(record)
        case_parts = str(record.get("case_name") or "").split(":")
        case_id = "_".join(case_parts[:2])
        if tuple(case_parts[:2]) not in by_dr and case_id in infer_stage_tests:
            infer_status = infer_stage_tests[case_id]
        if case_id not in profile_tests:
            case_id = str(record.get("demo_name") or case_parts[0])
        test_name = profile_tests.get(case_id, ("", ""))[0]
        represented_cases.add(case_id)
        infer_counts[infer_status] = infer_counts.get(infer_status, 0) + 1
        profile_counts[prof_status] = profile_counts.get(prof_status, 0) + 1
        cells = [
            f'<td style="{td_style}">{html.escape(test_name)}</td>',
            f'<td style="{td_style}">{html.escape(model_versions.get(case_id, {}).get("version", ""))}</td>',
            f'<td style="{td_style}">{html.escape(demo_label)}</td>',
            f'<td style="{td_style};color:{_status_color(infer_status)};'
            f'font-weight:bold">{html.escape(_status_label(infer_status))}</td>',
            f'<td style="{td_style};color:{_status_color(prof_status)};'
            f'font-weight:bold">{html.escape(_status_label(prof_status))}</td>',
        ]
        for metric in PROFILE_METRICS:
            cells.append(
                f'<td style="{td_style}">{html.escape(str(metrics.get(metric, "")))}</td>'
            )
        profile_rows.append(f"<tr>{''.join(cells)}</tr>")
    total_models = len(profile_rows)
    infer_tests = {
        _case_id(name): status.lower()
        for name, status, _duration in tests if name.startswith("test_dut_infer[")
    }
    infer_tests.update(infer_stage_tests)
    for case_id, (test_name, status) in profile_tests.items():
        if case_id in represented_cases:
            continue
        infer_status = infer_tests.get(case_id, "not_run")
        prof_status = status.lower().replace(" ", "_")
        if case_id in (missing_model_cases or set()):
            infer_status = prof_status = "no_model"
        profile_rows.append(
            f'<tr><td style="{td_style}">{html.escape(test_name)}</td>'
            f'<td style="{td_style}">{html.escape(model_versions.get(case_id, {}).get("version", ""))}</td>'
            f'<td style="{td_style}"></td>'
            f'<td style="{td_style};color:{_status_color(infer_status)};font-weight:bold">'
            f'{html.escape(_status_label(infer_status))}</td>'
            f'<td style="{td_style};color:{_status_color(prof_status)};font-weight:bold">'
            f'{html.escape(_status_label(prof_status))}</td>'
            f'<td style="{td_style}" colspan="{len(PROFILE_METRICS)}">No per-file profiling data recorded</td></tr>'
        )
    if not profile_rows:
        profile_rows.append(
            f'<tr><td style="{td_style}" colspan="{5 + len(PROFILE_METRICS)}">No profile data found</td></tr>'
        )
    profile_headers = "".join(
        f'<th style="{th_style}">{html.escape(header)}</th>'
        for header in (
            "TestCase Name", "VERSION",
            "demo:repo:file", "Infer", "Profile", *PROFILE_METRICS,
        )
    )
    infer_pass = infer_counts.get("pass", 0)
    profile_pass = profile_counts.get("pass", 0)
    model_note = (
        f'<p style="margin:0 0 8px 0">Per model file ({total_models} total). '
        f"Infer: {infer_pass} pass / "
        f"{infer_counts.get('fail', 0)} fail / "
        f"{infer_counts.get('not_run', 0)} not-run / "
        f"{infer_counts.get('skipped', 0)} skipped. "
        f"Profile: {profile_pass} pass / "
        f"{profile_counts.get('fail', 0)} fail."
        f" NOT RUN = no standalone inference for that model file (e.g. a helper "
        f"module such as <code>lm_head.vmfb.trim</code>). SKIPPED = known-debt "
        f"demo with no command builder yet.</p>"
        f"<p>NO model file = no model file available for inference or profiling; "
        f"this is not a runtime test failure.</p>"
    )

    example_table = ""
    if example_rows:
        example_header = "".join(
            f'<th style="{th_style}">{label}</th>'
            for label in ("TestCase Name", "TestCase Result", "Duration (s)")
        )
        example_table = (
            "<h3>Demo Test Results</h3>"
            f'<table id="example-results" {table_style}><tbody><tr>{example_header}</tr>'
            f'{"".join(example_rows)}</tbody></table>'
        )
    html_text = (
        "<!DOCTYPE html>\n"
        "<html><head><meta charset='utf-8'><title>Test + Profiling Summary</title></head>"
        '<body style="font-family:Arial,sans-serif;margin:24px">'
        "<h2>Test + Profiling Summary</h2>"
        f'<table {table_style}><tbody>{info_rows}</tbody></table>'
        f"{example_table}"
        "<h3>Host Setup Results</h3>"
        f'<table id="host-setup-results" {table_style}><tbody><tr>{host_header}</tr>{"".join(host_rows)}</tbody></table>'
        "<h3>DUT Deployment &amp; Inference Results</h3>"
        f'<table id="dut-inference-results" {table_style}><tbody><tr>{dut_header}</tr>{"".join(dut_rows)}</tbody></table>'
        "<h3>DUT Profiling Results</h3>"
        f"{model_note}"
        f'<table id="dut-profiling-results" {table_style}><tbody><tr>{profile_headers}</tr>{"".join(profile_rows)}</tbody></table>'
        "</body></html>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"Wrote combined summary: {out_path}")


def generate_summary(junit_path: Path, profile_dir: Path, out_path: Path) -> None:
    tests, junit_profile_records, junit_metadata, junit_model_versions = parse_junit(
        junit_path
    )
    file_profile_records = load_profile_json(profile_dir)
    profile_records = merge_profile_records(junit_profile_records, file_profile_records)
    infer_records = load_infer_json(profile_dir)
    infer_index = _build_infer_index(infer_records)
    file_metadata = load_prepare_metadata(profile_dir)
    metadata = {**file_metadata, **junit_metadata}
    file_model_versions = load_model_versions(profile_dir)
    model_versions = {**file_model_versions, **junit_model_versions}
    run_metrics = load_run_metrics(profile_dir)
    runtime_version = load_runtime_version(profile_dir)
    metric_gaps = load_run_metric_gaps(profile_dir)
    missing_model_cases: set[str] = set()
    example_stages: dict[str, list[dict[str, str]]] = {}
    for testcase in ET.parse(junit_path).getroot().findall(".//testcase"):
        name = testcase.get("name") or ""
        if name.startswith("test_example["):
            stages = _example_stages_from_property(testcase)
            example_stages[_case_id(name)] = stages
            missing_model_cases.update(
                stage["case_id"] for stage in stages
                if stage["phase"] == "profile"
                and "no profileable VMFB" in stage.get("error", "")
            )
        failure = testcase.find("failure")
        if (
            name.startswith("test_dut_profile[")
            and failure is not None
            and "no profileable VMFB" in (failure.get("message") or "")
        ):
            missing_model_cases.add(_case_id(name))
    build_html(
        tests, profile_records, metadata, model_versions, run_metrics,
        runtime_version, metric_gaps, out_path, infer_index, missing_model_cases,
        example_stages,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--junit",
        type=Path,
        default=Path("TEST-TorqExamplesTest.xml"),
        help="Final pytest JUnit XML report",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=Path("logs"),
        help="Directory containing *_profile.json fallback files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("test_and_profile_summary.html"),
        help="Combined HTML output path",
    )
    args = parser.parse_args()
    generate_summary(args.junit, args.profile_dir, args.out)


if __name__ == "__main__":
    main()
