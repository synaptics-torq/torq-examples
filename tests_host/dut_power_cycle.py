"""Environment configuration and adapter for the public torq.lab.burn API.

Power cycling requires ``NETBOOTER_IP``, ``NETBOOTER_OUTLET`` and
``TORQ_DUT_SERIAL`` in the environment. ``NETBOOTER_USERNAME`` and
``NETBOOTER_PASSWORD`` each default to ``admin`` in this suite.
``TORQ_ENV_CONFIG`` optionally supplies a Bash environment script for ADB checks.
PDU power control uses native HTTP; no external netbooter command is required.

``netbooter_ac_cycle_and_wait_for_adb`` owns the OFF/ON sequence and ADB polling.
Calling it requires an importable torq.lab with that API in the executing Python
environment. Importing this configuration alone does not require torq.lab.
``TORQ_DUT_POWER_CYCLE=0`` disables the pytest power preflight; the default is
``1``. It does not change an explicit call to ``power_cycle_dut()``.
"""

from __future__ import annotations

import os
import subprocess

POWER_OFF_WAIT_SECONDS = 5
POWER_ON_INITIAL_WAIT_SECONDS = 15
POWER_ON_TOTAL_WAIT_SECONDS = 45
ADB_POLL_INTERVAL_SECONDS = 5
ADB_CHECK_TIMEOUT_SECONDS = 5


class DutPowerCycleError(RuntimeError):
    """Raised when the test runtime cannot power-cycle or rediscover the DUT."""


def dut_power_cycle_enabled() -> bool:
    """Keep the power preflight enabled unless explicitly disabled."""
    value = os.getenv("TORQ_DUT_POWER_CYCLE", "1").strip()
    if value not in ("0", "1"):
        raise DutPowerCycleError("TORQ_DUT_POWER_CYCLE must be '0' or '1'")
    return value == "1"


def power_cycle_dut() -> None:
    """Validate external configuration, then delegate power and ADB readiness."""
    netbooter_ip = os.getenv("NETBOOTER_IP", "").strip()
    netbooter_outlet = os.getenv("NETBOOTER_OUTLET", "").strip()
    adb_serial = os.getenv("TORQ_DUT_SERIAL", "").strip()
    username = os.getenv("NETBOOTER_USERNAME", "admin")
    password = os.getenv("NETBOOTER_PASSWORD", "admin")
    env_config = os.getenv("TORQ_ENV_CONFIG", "").strip() or None
    missing = [
        name for name, value in (
            ("NETBOOTER_IP", netbooter_ip),
            ("NETBOOTER_OUTLET", netbooter_outlet),
            ("TORQ_DUT_SERIAL", adb_serial),
        ) if not value
    ]
    if missing:
        raise DutPowerCycleError(
            "DUT power-cycle configuration missing: " + ", ".join(missing)
            + "; configure the target or set TORQ_DUT_POWER_CYCLE=0 in pytest."
        )
    try:
        from torq.lab.burn import NetBooterError, netbooter_ac_cycle_and_wait_for_adb
        from torq.lab.pipeline.remote import RemoteCommandError
    except ImportError as exc:
        raise DutPowerCycleError(
            "DUT power control requires an importable "
            "torq.lab.burn.netbooter_ac_cycle_and_wait_for_adb "
            f"in the executing Python environment: {exc}"
        ) from exc

    env_script = env_config
    print(
        f"[dut_power_cycle] Target: {netbooter_ip} outlet {netbooter_outlet}; "
        f"ADB serial: {adb_serial}; "
        f"ADB environment: {env_script or 'current environment'}.",
        flush=True,
    )
    try:
        netbooter_ac_cycle_and_wait_for_adb(
            netbooter_ip,
            netbooter_outlet,
            adb_serial,
            power_off_delay=POWER_OFF_WAIT_SECONDS,
            initial_boot_wait=POWER_ON_INITIAL_WAIT_SECONDS,
            adb_timeout=POWER_ON_TOTAL_WAIT_SECONDS,
            adb_poll_interval=ADB_POLL_INTERVAL_SECONDS,
            adb_check_timeout=ADB_CHECK_TIMEOUT_SECONDS,
            env_script=env_script,
            username=username,
            password=password,
        )
    except (
        OSError, subprocess.SubprocessError, RemoteCommandError, NetBooterError, ValueError,
    ) as exc:
        message = (
            f"DUT power cycle or ADB readiness check failed: {exc}; "
            "manual intervention is required to check the environment."
        )
        print(f"[dut_power_cycle] {message}", flush=True)
        raise DutPowerCycleError(message) from exc

    print(
        f"[dut_power_cycle] ADB device {adb_serial} is online.",
        flush=True,
    )


if __name__ == "__main__":
    power_cycle_dut()
