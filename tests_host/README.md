# tests_host

Host-driven test suite for the torq-examples demo validation flow.

## Architecture

Pytest runs directly in the Python environment that invokes it. Engineers can
use a prepared local environment; CI can provide a job container independently
of the suite. Model preparation and testing run in that same environment.
DUT power control is part of pytest:

0. **DUT preflight** (`dut_power_cycle.py`) — the session-scoped `dut_ready`
   fixture power-cycles the DUT and waits for ADB as the first preparation step
   of the test pipeline, using the public `torq.lab.burn` API. It runs once per
   pytest session, before model setup or DUT deployment. A preflight failure
   blocks both stages and is reported as a pytest setup error. PDU control uses
   native HTTP; ADB uses the server configured in the current environment.
   Set `TORQ_DUT_POWER_CYCLE=0` to leave board power unchanged and omit this
   power preflight; deployment still checks remote connectivity.
1. **Host-side model preparation** (`host_converter.py`) — checks the active
   Python 3.12 environment, required system commands, Torq APIs, and package
   requirements, then runs `setup_demos.py` (or per-model `setup_demo.py` for
   multi-model demos) with that same interpreter. Missing prerequisites are
   reported with install guidance; model preparation does not install packages
   or start another container. Versioned model artifacts use the model cache;
   HEAD models use a temporary session directory.
2. **Shared DUT preparation** (`example_setup.py` and `dut_deploy.py`) —
   after the shared preflight and host preparation, a session fixture locks
   the selected board without another power cycle.
   Power-enabled runs require an explicit PDU target and `TORQ_DUT_SERIAL`;
   without power cycling, an existing Torq allocation or another local ADB
   board can be used.
   It wipes and rebuilds the DUT workspace once (no stale-file pollution),
   installs the aarch64 runtime wheel, and either swaps the NPU
   kernel module or keeps the already-loaded board module when no KO artifact
   was supplied.
   Connectivity, workspace, KO, and runtime installation failures stop shared
   preparation and appear as setup errors on the selected demo cases.
3. **One test per demo** (`test_example.py`) — `test_example[demo]` uploads each
   successfully prepared model, runs inference, and runs repo-root
   `profile.py --repeat 3` (seven metrics). A demo with multiple model
   repositories still produces one pytest/JUnit result. Model failures are
   accumulated without blocking its other models or other demos. Failed host
   preparation/uploads block inference and profiling only for that model;
   inference failure does not prevent profiling. Logs and per-file JSON
   records retain the detailed results.

Host environment checks, board locking, workspace setup and KO/runtime
installation are shared session fixtures. Only demos selected by pytest are
prepared, including when selecting an individual node or using `-k`.
Dependencies, rather than a collection-sorting hook, enforce the phase order.

The runtime wheel and KO under test can come from a test build or a local build
(`TORQ_DUT_RUNTIME_WHEEL`, `TORQ_DUT_KO`). If supplied through
`TORQ_DUT_RUNTIME_WHEEL_SHA256` and `TORQ_DUT_KO_SHA256`, their fingerprints
are recorded in `prepare_metadata.json` and the HTML/JSON reports. The suite
does not calculate or verify these values.
The reported Torq Runtime Version is collected from the DUT after the test
wheel is successfully installed, not from the previously installed runtime.
If `pip list` fails, does not show `torq-runtime`, or its output cannot be
saved, the runtime installation stage is marked failed even if installation
itself succeeded.

The active Python environment gets `torq.lab` from the compatible host compiler
wheel. Obtain
compatible host and DUT wheels from the selected public
[compiler release](https://github.com/synaptics-torq/torq-compiler/releases)
or your build outputs. The host wheel must provide `torq.lab.boards` allocation
and `setup_board` APIs, the structured remote command/transfer APIs, and, for power-enabled runs,
`torq.lab.burn.NetBooter` and `netbooter_ac_cycle_and_wait_for_adb`.
Install the host wheel in the active Python 3.12 environment (or expose the
compiler checkout's `python/` directory through `PYTHONPATH`).
The model cache defaults to `~/.cache/torq-examples`, or the directory specified
by `TORQ_MODEL_CACHE_DIR`. Versioned models use
`<cache>/<version>/models/<org>/<repo>/`; the suite logs whether the model
directory exists, and the examples setup validates and refreshes its manifest.
The directory is shared between runs, so coordinate concurrent users. HEAD
models use session-local temporary model and Hugging Face caches, removed after
the session. Version names containing path separators are URL-encoded.
On the Shanghai runner, CI and manual container runs mount
`/home/jenkins/model_cache/torq-examples` as `TORQ_MODEL_CACHE_DIR`. Prepare
that directory on the runner with permissions for the container user before
starting a run; container-created files may be owned by root.

## Test entries

- `test_example.py` — the only production test entry: one parameterized case
  for each demo. For example, `test_example[object_detection]` covers both of
  that demo's model repositories.
- `example_setup.py` — shared fixtures for the host environment,
  selected host models, board lease and DUT software preparation.
  Multi-model demos prepare each model repository independently using the
  demo's `setup_demo.py` CLI and save separate
  `<demo>_<model>_host_setup.log` files. One model's failure does not block
  preparation of another model in the same demo. Single-model demos keep
  using `setup_demos.py`. Each case checks that its model directory exists
  and is non-empty; setup errors are printed immediately.
  Setup uses the actual checkout path and stops on directory or dependency
  failures. Per-model logs and console summaries include model-setup timings
  and exit codes. `model_setup` covers the full setup command, including model
  downloads, not just network transfer.
- Demos without an inference command builder still run profiling and are
  skipped with an explicit reason only if no other phase failed.
- EmbeddingGemma-2 inference runs the text-query session by default. Runtime
  errors (including XRAM allocation failures) are reported as failures, not skips.

## Infrastructure

- `demo_registry.py`: AST discovery of demos/models from `setup_demos.py`
  (never executed; also the authoritative source for app dirs and model
  repo IDs — `dut_deploy.py` prefers it over its built-in spec table)
- `board_control.py`: existing Torq allocation selection and public board-lock
  API integration, with suite-local ADB discovery as a standalone fallback
- `conftest.py`: repository-local pytest plugin (artifact cleanup, console
  tee, JUnit + combined HTML generation, failure semantics)
- `generate_test_summary.py`: merges JUnit results with structured
  profiling records into one HTML report. Demo Test Results maps one-to-one
  to the pytest cases; Host Setup, DUT Deployment & Inference, and DUT Profiling
  tables retain stage/model details. Only Host Setup includes
  the Hugging Face revision column. Profiling retains per-file metrics and
  shows failed cases even when no profiling data was produced.

## Run and report generation

### Structured ADB command results

The upstream compiler package's `torq.lab.pipeline.remote.ADBCommandRunner`
provides `run_cmd_result(command, timeout=...)`, returning a
`subprocess.CompletedProcess[str]` with `returncode`, `stdout`, and `stderr`.
Unlike `run_cmd()`, it captures stdout/stderr separately and returns non-zero
ADB/shell exit codes instead of raising for them. Timeouts and process-launch
failures raise `RemoteCommandError`.

Omitting `timeout` or passing `None` uses the runner's instance timeout;
a numeric value overrides only that invocation. String scripts preserve
quoting. For both ADB and SSH, `run_cmd()` accepts either a complete shell
script string (unchanged) or an argv list of raw, unquoted arguments (serialized
with `shlex.join()`). Use strings for shell syntax such as pipes, redirections,
variable assignments, loops, and `time` blocks; do not wrap a whole script in
a list or pre-quote individual argv elements. `run_cmd_result()` uses the same
contract on ADB. Return values, exit-code handling, stream capture, and timeout
behavior remain unchanged.

```python
runner.run_cmd(["printf", "%s", "Hello world"])
runner.run_cmd("printf '%s\\n' 'Hello world' | cat")
```

The deployment driver's `_shell()` uses this API and maps the exit code and
separate streams into `PhaseResult`, retaining its per-call timeouts and
command logs. Non-zero exits remain phase results; runner initialization or
execution exceptions are reported as `DutDeployError`. The ADB runner is reused
for the acquired board and closed when it is released.

Model directories, kernel modules, runtime wheels, and generated WAV files are
uploaded through the same ADB runner's `copy_files(..., board_dst=True)`.
On ADB, `copy_files()` also accepts a per-call `timeout` and `check=False` to
return a `CompletedProcess[str]` with separate streams and a non-raising exit
code, which `_push()` maps into `PhaseResult`. Without `check=False`, its
existing return value (`None`) and raise-on-nonzero behavior are unchanged.
Model uploads retain their 10800-second timeout; other uploads use 3600 seconds.
For binary payloads that must be streamed to a remote shell command's stdin,
use `run_cmd_result_with_input(command, input_data, timeout=...)`; for example,
the source archive is sent to `tar -xf -` this way without creating a temporary
archive file.

### Setup and execution

The full suite requires Linux/POSIX and access to a compatible DUT.
The default power preflight also requires a configured power controller; disable
that preflight when using an already configured board. Native Windows
Python/Git Bash is not sufficient: host model
preparation uses POSIX UID/GID, and board locking uses `fcntl`.

**Before running:** reserve the DUT and ensure no other job is using it. The
suite power-cycles the board by default, replaces its runtime, optionally replaces its NPU
module, and deletes/rebuilds the configured DUT workspace. It also cleans
previous report artifacts at the configured output locations. Never point
`TORQ_DUT_REMOTE_ROOT` at a shared directory or a system directory.

#### Host and DUT prerequisites

In the environment that executes the test session:

- Ubuntu 24.04 (or compatible Linux), x86_64, glibc 2.39+, and Python 3.12.
- `bash`, `tar` and `adb` available on `PATH`. Git is useful for source
  checkouts and commit metadata. An external `netbooter` command is not
  required.
- A prepared Python environment containing `pytest`, the root and selected
  demo requirements, and a compatible host compiler wheel providing the
  required `torq.lab` APIs. The suite validates these prerequisites and exits
  with missing packages/commands and install guidance; it does not install
  them.
- Network access to the Python package index and Hugging Face for model
  downloads. Configure proxy and CA trust in the active environment if
  required.
- Writable source/output directories and enough disk space for downloaded
  models and reports.

On the DUT:

- For a local ADB DUT, run `adb devices` on the
  host and confirm that the intended DUT is listed with status `device`.
  The first column is its ADB serial/device identifier, not a required hardware
  name; use the identifier actually reported for your board.
- Alternatively, reuse the compiler's ready Torq allocation over SSH using its
  control file, board user and private key. The key must be readable at the
  configured path in the environment running pytest.
- Remote shell permissions to create the workspace and load/unload the NPU kernel
  module.
- Python 3 with venv/pip and `tar`. The suite creates the DUT venv and installs
  root and per-demo requirements; the DUT therefore also needs package-index
  access and appropriate proxy/CA trust.
- Firmware compatible with the selected KO/runtime. The runtime wheel must
  match the DUT's aarch64 architecture and Python ABI, not the host's.
  The runtime and downloaded models must also use compatible VMFB formats.

The suite uses pre-compiled models. Plain pytest does **not** download the
host compiler wheel, runtime wheel, or KO, resolve release artifacts, or
prepare DUT firmware. For native pytest, install the compatible host compiler
wheel in the active virtual environment (or set `PYTHONPATH` to the compiler
checkout's `python/` directory). The host wheel must provide
`torq.lab.boards`, `torq.lab.pipeline.remote`, and, for power-enabled runs,
`torq.lab.burn`. For development builds, use compatible artifacts from the
intended build. Obtain the artifacts and prepare compatible DUT firmware
before starting.

The suite no longer vendors a `torq/` source directory. It reuses existing
allocations through `torq.lab.boards`, or initializes a standalone ADB pool
when no allocation is configured; remote ADB/SSH commands come from
`torq.lab.pipeline.remote` in the upstream compiler package. Make that package
importable to the active Python by installing the wheel or setting `PYTHONPATH`
to the compiler checkout's `python/` directory.
Tests for
`torq.testing.remote_testing` are skipped when that in-tree-only module is not
available in the installed wheel.

#### External power-control configuration

No PDU address, outlet, board identifier or user-specific environment path is
bundled with the suite. Configure your own target before enabling power control:

```bash
export TORQ_DUT_POWER_CYCLE=1
export NETBOOTER_IP=pdu.example.com       # replace with your PDU address
export NETBOOTER_OUTLET=1                # replace with the DUT's outlet
export TORQ_DUT_SERIAL=example-adb-device # replace with its ADB identifier
# Optional ADB tool setup, kept outside the checkout:
# export TORQ_ENV_CONFIG="$HOME/.config/torq-examples/environment.sh"
```

Keep actual settings and credentials in your shell, a file outside the
repository, or CI environment/secrets. Do not commit machine-specific settings.
With power cycling enabled (the default), all three target variables above
are required; missing settings fail before any PDU request. Make sure the
outlet powers the selected DUT. Otherwise set `TORQ_DUT_POWER_CYCLE=0`.

[dut_power_cycle.py](dut_power_cycle.py) reads configuration at call time and
delegates to `torq.lab.burn.netbooter_ac_cycle_and_wait_for_adb`. Optional
`TORQ_ENV_CONFIG` is passed as `env_script`; the file and any paths or commands
it references must be available in the environment running pytest.
PDU credentials are `NETBOOTER_USERNAME` and `NETBOOTER_PASSWORD`, each defaulting
to `admin` in this suite only. Override them for devices with changed credentials.
They are passed explicitly without being printed; the Torq public API itself
has no built-in password.

The test runtime must reach the configured PDU and ADB server.
`ADB_SERVER_HOST` / `ADB_SERVER_PORT`, if set, must select the intended server.
Timing settings remain declared in `dut_power_cycle.py`:
5 seconds powered off, a 15-second initial boot wait, and a 45-second ADB
deadline after power-on, with 5-second poll intervals and per-query timeouts.
Retry and timeout behavior is owned by the public API; ADB command timeouts
are propagated as failures rather than retried by the suite.

Check ADB connectivity before starting:

```text
$ adb devices
List of devices attached
example-adb-device    device
```

Use the serial actually shown for your DUT, not the example identifier.
An empty list, `offline`, or
`unauthorized` is not a successful connection: resolve connectivity,
permissions, or authorization first. If multiple devices are listed, verify
the intended DUT with `adb -s <your-adb-serial> shell echo ok`.

#### Reuse a compiler board allocation without power cycling

The board control file is selected in this order:

1. `--torq-bench-control-file PATH` (must already exist).
2. `TORQ_BOARDS_CONTROL`.
3. `$HOME/.config/torq-control.json`, if present, as in compiler tests.
4. `board_control.json` beside `dut_deploy.py` for standalone ADB allocation.

For example, after preparing a compatible board or emulator with the compiler
tools, keep the same environment and run:

```bash
export TORQ_DUT_POWER_CYCLE=0
unset TORQ_DUT_SERIAL  # choose an available board from the existing allocation
# Set the normal model policy and runtime/KO artifact inputs as documented below.
python -m pytest tests_host
# Or explicitly select a different existing allocation:
python -m pytest tests_host --torq-bench-control-file /path/to/torq-control.json
```

`TORQ_DUT_SERIAL` can optionally pin an address in that allocation (an ADB serial
or an SSH host/IP). The suite uses the public `BoardsControl.board()` context
to lock one available board, respecting locks held by other tests. It releases
only its own test lock, not the allocation, emulator or Jenkins job. Existing
control files must describe a ready allocation; malformed files fail instead
of falling back to other attached devices. If the selected standalone ADB file
does not exist, the suite initializes it from connected devices.

Reuse refers to the allocation and connection settings, not to skipping
deployment: runtime-wheel input is still required, the configured workspace is
still rebuilt, and KO behavior remains controlled by `TORQ_DUT_KO`. An emulator
must meet the same aarch64/Python/runtime requirements as the physical DUT.
The Jenkins backend requires the same environment as compiler board operations;
the local ADB backend does not require Jenkins credentials.

Concurrent users of the same DUT must use the same control file. For the
power-enabled flow, reserve the bench separately because its preflight
power cycle still occurs before board locking.

#### Environment variables

| Variable | Requirement/default | Purpose |
| --- | --- | --- |
| `TORQ_TEST_MODE` | Recommended; default `release` | `release` or `dev` model policy. |
| `TORQ_MODEL_VERSION` | Required in `dev`; recommended in `release` | HF revision such as `v2.3.0`; `main` is also supported in dev. Release mode without a pin uses the examples `VERSION`. |
| `TORQ_MODEL_CACHE_DIR` | Optional; `~/.cache/torq-examples` | Persistent cache root for versioned models; HEAD models are not stored here. |
| `TORQ_DUT_RUNTIME_WHEEL` | Required | Absolute host path to the aarch64 runtime wheel. |
| `TORQ_DUT_KO` | Required and non-empty | Absolute host path to `syna_npu.ko`, or `on_board_default` to retain the already-loaded module. |
| `TORQ_DUT_POWER_CYCLE` | Optional: `1`; accepts only `0` or `1` | `1`: configured PDU power preflight. `0`: leave power unchanged. |
| `NETBOOTER_IP`, `NETBOOTER_OUTLET` | Required when power cycling is enabled; no defaults | PDU address and outlet powering the target DUT. |
| `TORQ_DUT_SERIAL` | Required with power cycling; otherwise optional | Power cycling requires the target ADB serial. Without it, optionally pin an ADB serial or SSH host/IP through the selected pool lock. |
| `TORQ_ENV_CONFIG` | Optional; no default | External Bash environment file for ADB preflight checks. |
| `TORQ_DUT_REMOTE_ROOT` | Optional: `/home/torq-examples` | Dedicated DUT workspace; deleted and rebuilt during deployment. |
| `TORQ_BOARDS_CONTROL` | Optional; compiler default file is auto-detected before suite-local fallback | Shared control file; CLI `--torq-bench-control-file` takes precedence. Use the same absolute path across runs/users. |
| `TORQ_DUT_RUNTIME_WHEEL_SHA256`, `TORQ_DUT_KO_SHA256` | Optional | Precomputed artifact fingerprints to record; not calculated or verified by pytest. |
| `HF_TOKEN` | When needed | Token for gated/private model access; do not commit it. |
| `HF_ENDPOINT` | Optional | Alternative Hugging Face endpoint. |
| `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` (or lowercase forms) | Network-dependent | Configure network access; exclude lab endpoints from proxying where appropriate. |
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD` | Recommended: `1` | Prevent unrelated installed pytest plugins from affecting the run. |
| `NETBOOTER_USERNAME`, `NETBOOTER_PASSWORD` | Optional: each defaults to `admin` in this suite | PDU credentials passed to the public API; override for devices with changed credentials. |

CI-specific release/build selection is outside pytest. Supply the intended
checkout, model revision and artifact paths through the documented inputs.

#### Example: direct release run

The suite is included in the torq-examples repository. Clone or update that
repository normally, then run its checked-in `tests_host/` directory.
There is no separate suite checkout, copy or manual placement step.

Run the following in **Bash on the Linux host**, from the root of that
torq-examples checkout. Replace the checkout and artifact placeholders with
real absolute paths:

```bash
cd /absolute/path/to/torq-examples

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pytest requests -r requirements.txt
python -m pip install /path/to/compatible/torq_compiler-*.whl
while IFS= read -r -d '' requirements; do
    python -m pip install -r "$requirements"
done < <(find . -mindepth 2 -name requirements.txt ! -path "./tests/*" -print0 | sort -z)

export TORQ_TEST_MODE=release
export TORQ_MODEL_VERSION=v2.3.0
export TORQ_DUT_RUNTIME_WHEEL=/absolute/path/to/runtime.whl
export TORQ_DUT_KO=/absolute/path/to/syna_npu.ko
# Alternatively, keep the loaded board module:
# export TORQ_DUT_KO=on_board_default

export TORQ_DUT_POWER_CYCLE=0  # use the existing board without PDU control
export TORQ_DUT_SERIAL=example-adb-device  # replace with your board identifier
export TORQ_DUT_REMOTE_ROOT=/home/torq-examples
# Instead of installing the wheel above, set:
# export PYTHONPATH=/path/to/compiler-checkout/python
# For multiple host users, use an agreed shared writable directory instead.
mkdir -p "$HOME/.cache/torq-examples-test"
export TORQ_BOARDS_CONTROL="$HOME/.cache/torq-examples-test/board_control.json"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

python --version
command -v bash tar adb
adb devices
test -f "$TORQ_DUT_RUNTIME_WHEEL"
if [ "$TORQ_DUT_KO" != on_board_default ]; then
    test -f "$TORQ_DUT_KO"
fi

# Deployment checks connectivity; opt into PDU configuration as documented above.
python -m pytest tests_host
```

For dev testing, set `TORQ_TEST_MODE=dev`, choose an explicit
`TORQ_MODEL_VERSION`, and point to the intended dev runtime/KO artifacts.
Changing the mode alone does not select or download a different runtime.

If startup fails, check any configured environment-script path, Python
prerequisites, PDU reachability, ADB authorization/permissions, proxy/CA
settings, and artifact paths first. Missing HF revisions must be resolved by selecting an available,
compatible revision; the suite does not silently fall back to another version.

### Running and inspecting reports

Run the complete suite from the root of the torq-examples checkout containing
`tests_host/` (fixture dependencies enforce
DUT preflight -> selected host preparation -> shared DUT preparation -> per-demo execution,
regardless of collection order):

	python3.12 -m pytest tests_host

Run a single demo, including all of its model repositories:

```bash
python3.12 -m pytest 'tests_host/test_example.py::test_example[object_detection]'
```

The default test collection includes only `test_example.py`, not helper unit
tests in `unit_tests/`. There are no separate host/deployment/inference/profile
pytest cases. Each demo's final result combines all required stages.
With `TORQ_DUT_POWER_CYCLE=1`, the session preflight performs one DUT
power-off/power-on sequence before the pipeline starts; later stages and
teardown do not repeat it. With `0`, no power preflight is performed.

All helper unit tests live in `unit_tests/` and mock hardware interactions.
Test files use `test_*.py` without an additional `_unit` suffix; production
and utility modules use descriptive snake_case names without the `test_` prefix.
Run them explicitly from the examples root, with separate artifact paths to
avoid cleaning previous pipeline results:

```bash
unit_results="$(mktemp -d)"
python -m pytest tests_host/unit_tests \
  --junitxml="$unit_results/results.xml" \
  --torq-profile-dir="$unit_results/logs" \
  --torq-summary-html="$unit_results/summary.html"
```

Standalone debugging without pytest (engine drivers, no DUT needed for
host stage, no suite layout needed):

	TORQ_TEST_MODE=dev TORQ_MODEL_VERSION=v2.3.0 \
	  python3 tests_host/host_converter.py <examples_root> [demo ...]
	TORQ_DUT_RUNTIME_WHEEL=... TORQ_DUT_KO=... \
	  python3 tests_host/dut_deploy.py <examples_root> [demo ...]

Every invocation produces:

- `TEST-TorqExamplesTest.xml`: final pytest JUnit report
- `torq_examples_report.json`: `examples` contains one overall result per demo;
  `summary.example_results` counts those outcomes. Existing `models` entries
  retain per-file inference/profile statuses and metrics independently of
  the overall demo result.
- `test_and_profile_summary.html`: combined test + profiling report
  (run info, per-case results with model VERSION / HF revision, TTFT /
  tok/s for LLM demos, seven profiling metrics)
- `torq-examples/logs/`: per-phase logs and `*_infer.json` / `*_profile.json` records

Runtime inference measurements are stored as numeric values in each
`logs/<demo>_infer.json` record's `metrics`: `ms`, `ttft_ms`, `tok_s`, `rtf`,
and, for per-frame detection/pose/face inference, `inference_ms` and `fps`.
Only values actually printed by the demo are recorded; missing measurements
remain absent. FPS is derived as `1000 / inference_ms` (not end-to-end video
throughput). Multiple measurements within one command are averaged; FPS uses
the mean frame inference time. The HTML inference table includes derived FPS
and lists FPS separately by VMFB when a test covers multiple model files;
other metrics from multiple commands in the same row use arithmetic means.
JSON export retains each command's measurements without display rounding.
Reports prefer inference JSON; old runs without these fields retain log parsing.
Per-VMFB profiling data stays separate in `*_profile.json`.
The HTML profiling table shows Infer and Profile results without a duplicate
testcase-result column. When the profiling failure reports no available VMFB,
both result cells show `NO model file`. Other failures retain their result
labels; this presentation change does not change pytest or JSON statuses.

To regenerate only the HTML from existing artifacts:

	python tests_host/generate_test_summary.py --junit TEST-TorqExamplesTest.xml --profile-dir torq-examples/logs --out test_and_profile_summary.html

### CI integration

CI should check out torq-examples, obtain compatible artifacts, and provide
the environment variables above before running the checked-in suite.
When using a CI job container, prepare its dependencies and provide access to
the configured ADB server, board control files and any required devices.
Keep board addresses, credentials and any firmware preparation in the CI
configuration rather than this public repository.
Use run-specific report paths and coordinate access to shared boards and
caches. The suite cleans known previous report artifacts at its configured
output locations, so concurrent jobs must not share those output paths.

## Model modes

- `TORQ_TEST_MODE=release` (default): demos consume pre-compiled models
  published on HuggingFace, version-anchored to the checked-out torq-examples
  `VERSION` file (e.g. 2.3.0 -> v2.3.0). Setting `TORQ_MODEL_VERSION` pins an
  explicit release instead.
  Models are not compiled locally; the DUT runtime wheel and kernel module
  are under test. The host compiler wheel still supplies the lab APIs.
- `TORQ_TEST_MODE=dev`: also downloads pre-compiled models from HuggingFace,
  pinned by `TORQ_MODEL_VERSION` (required). No model compilation is required;
  the host compiler wheel still supplies the lab APIs. The runtime wheel and
  optional KO can be identified in reports by supplying their SHA-256 values.

## Important boundary

This layer is intentionally not a validation suite for the helper
implementation itself. The object under test is the real demo stack
(runtime × ko × models × examples code) on the DUT, not the Python
orchestration used to drive it.
