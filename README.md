# Torq Examples

Simple examples demonstrating inference and profiling with [Torq](https://synaptics-torq.github.io/torq-compiler/v/latest/), using pre-compiled VMFB model binaries.

## Available Demos

| Demo | Description |
|------|-------------|
| [gemma3](gemma3/) | Interactive chat with Gemma 3 270M |
| [functiongemma](functiongemma/) | Offline function calling with FunctionGemma 270M (BF16 recommended; precision comparison included) |
| [qwen2.5](qwen2_5/) | Interactive chat with Qwen2.5 0.5B Instruct |
| [qwen3](qwen3/) | Interactive chat with Qwen3 0.6B (non-thinking mode) |
| [moonshine](moonshine/) | WAV file transcription with Moonshine-tiny (EN) |
| [moonshine_streaming](moonshine_streaming/) | Real-time microphone streaming transcription with Moonshine-tiny (EN) |
| [object_detection](object_detection/) | YOLOv8n, YOLOv26n and YOLOv26s image and video object detection |
| [LiquidAI-LFM2.5](LiquidAI/LiquidAI-LFM2.5/) | Interactive text chat with LiquidAI LFM2.5 (230M / 350M) |
| [LiquidAI-LFM2-VL-450M](LiquidAI/LiquidAI-LFM2-VL-450M/) | Image captioning / VLM with LiquidAI LFM2-VL-450M (INT8) |
| [pose_estimation](pose_estimation/) | YOLOv8n pose estimation |
| [Face_ID](Face_ID/) | Face detection on an image file |
| [EmbeddingGemma-2](EmbeddingGemma-2/) | Multimodal embeddings (text, image, video, audio) with Google EmbeddingGemma-2, and search over a media folder |


## Setup

Requires Python 3. 

1. Use a virtual environment and install requirements. 

    From the repo root:

    ```sh
    python3 -m venv .venv --system-site-packages

    source .venv/bin/activate
    pip install -r requirements.txt
    ```

2. Additionally, install any demo-specific dependencies:

    Enter the demo directory. Install its requirements. Jump back to the repo root.

    ```sh
    cd <demo app directory>
    pip install -r requirements.txt  # if present
    cd ..
    ```

    Examples: 
    ```sh
    # Example: Gemma 3
    cd gemma3
    pip install -r requirements.txt
    cd ..

    # Example: Object Detection
    cd object_detection
    pip install -r requirements.txt
    cd ..
    ```

3. Run the setup script to install the repo on your Python path and download model assets:


    From the repo root: 
    ```sh
    # Set up a specific demo
    python setup_demos.py gemma3

    # Or set up everything
    python setup_demos.py --all
    ```

Individual demos also have their own `setup_demo.py` for customizing setup, but the top-level `setup_demos.py` must be run at least once first.

Downloaded models are stored in `./models/` by default. Override with the `$MODELS` environment variable. Setup writes a small `.manifest.json` next to each downloaded model, so re-running setup reuses complete downloads and repairs incomplete model directories.

### Model versions

This repo's version is recorded in the `VERSION` file at the root and tracks the torq-compiler release the demos are tested against. `requirements.txt` pins `torq-runtime` to exactly that version, so after pulling a new torq-examples release, re-run `pip install -r requirements.txt`; setup and every demo warn when the installed runtime does not match `VERSION`. Model compatibility is judged on `major.minor` only, since patch releases are guaranteed not to break it: torq-runtime `2.3.1` with `VERSION` `2.3.1` runs models tagged `v2.3.*`. Built-in model repos on Hugging Face carry matching tags, so a checkout of examples `2.3.4` downloads and maintains the models at tag `v2.3.4`, or at the newest `v2.3.*` tag if the repo has no `v2.3.4`. Setup **fails loudly** if no tag of that series exists in a model repo.

- Re-running setup or starting a demo re-checks the tracked tag and refreshes the local copy if the tag moved upstream or local files went missing/corrupt. When the tag moved, only the files whose content actually changed are re-downloaded (the manifest records per-file hashes); a copy whose manifest predates per-file tracking is re-downloaded in full once and then upgrades its manifest.
- A model is **never** upgraded to a newer version on its own within a release series: it stays on the version it was set up with. There is no `latest` tracking.
- Re-running setup without a version moves every model back to the `VERSION` tag. When `VERSION` moves to a new `major.minor` series (e.g. after pulling torq-examples `3.0.0`), models that were not pinned also follow it on the next demo run, without re-running setup; if a model repo has no tag of the new series yet, the model is kept on its old version with a warning.
- `--model-version vX.Y.Z` (per-demo `setup_demo.py` or `setup_demos.py`) pins a specific model version. A pinned version is kept in sync with its own tag but never upgraded, not even by a `VERSION` series change, until you re-run setup without `--model-version`.
- Setup and the demos warn when a pinned model's version is not in the same `major.minor` series as `VERSION`, since it may fail to load or run.
- `name:version` in a model argument pins a single model, e.g. `python setup_demo.py instruct:v2.0.0 custom/gemma3`.
- Custom (non-Synaptics) repos have no default version: `python setup_demo.py custom/gemma3` downloads the repo's latest (HEAD) revision, untracked.
- `--no-update` downloads without writing a `.manifest.json`; the model is then excluded from the tracking system entirely (no checks, no refreshes), at your own risk.

### Offline / airgapped runs

Version checks use a short timeout (default 5s; override with `TORQ_HF_CHECK_TIMEOUT`) and fall back to the local files with a warning when Hugging Face is unreachable, so the demos run fully offline once their models are present. To skip the check entirely (for fast or airgapped runs), pass `--no-refresh` to a demo's `infer.py`.

> [!TIP]
> Some models may require a HuggingFace access token. Set `HF_TOKEN` in your environment before running setup:
> ```sh
> export HF_TOKEN=hf_...
> ```
> or
> ```sh
> HF_TOKEN=hf_... python setup_demos.py
> ```

## Running a Demo

Each demo lives in its own directory. To run a demo, `cd` into its directory and run the demo scripts from inside the demo directory. For example, Gemma 3 interactive chat:

```sh
python src/infer.py -m ../models/Synaptics/gemma-3-270-GPTQ-int4-it-torq/transformer.vmfb --instruct-model
```

The `-m`/`--model` (or `--model-dir`) flag is optional in every demo: it defaults to the model the demo's setup downloaded, and fails with a pointer to `setup_demos.py` when no local model is present.

Run `python src/infer.py -h` to see all available inference options.

## Run a local batch-prefill export

Build the model on the host with the [torq-tools batch-prefill exporter](https://github.com/synaptics-torq/torq-tools/blob/main/src/torq/models/README.md#batched-prefill). Copy the VMFBs, config, tokenizer files and any NumPy tables from the export's `compiled/` directory into one directory on the board. The MLIR files are optional diagnostics.

Install the demo dependencies on the board as above. For an export from a source build, install the runtime wheel from the same compiler revision. Pass the wheel alongside the requirements so pip can resolve the v3.0.0 runtime pin from the file.

```sh
python -m pip install -r requirements.txt /path/to/torq_runtime-3.0.0-cp312-cp312-manylinux_2_39_aarch64.whl
```

For example, from the examples root, run a local LFM2.5 230M export:

```sh
python LiquidAI/LiquidAI-LFM2.5/src/infer.py -m /path/to/bundle/transformer.vmfb \
    --instruct-model --no-refresh
```

The VMFB provides the prompt chunk sizes. The demo logs them when it starts and uses the same decoder for prefill and generation. Use a prompt long enough to reach a compiled chunk size above one. Local exports work without downloading demo models via `setup_demos.py`.

> [!IMPORTANT]
> Torq v3.0.0 removes support for separate fixed-size `transformer_prefill.vmfb` models. The regular `transformer.vmfb` now supports dynamic batch sizes. Use `--no-batch-prefill` to force single-token prefill.
> Remove `--with-batch-prefill` and `--batch-prefill-model` from your commands. Replace `--no-batch-prefill-model` with `--no-batch-prefill`.

## Profiling

`profile.py` at the repo root is a model-agnostic profiling tool. Point it at any VMFB:

```sh
python profile.py models/Synaptics/gemma-3-270-GPTQ-int4-it-torq/transformer.vmfb -r 5
```

## Validation

Some demos include built-in validation scripts. For example, Gemma 3 can be validated on a text translation dataset:

```sh
cd gemma3
python src/validate.py -m ../models/Synaptics/gemma-3-270-GPTQ-int4-it-torq/transformer.vmfb --instruct-model --max-samples 10
```

Run the validation script with `-h` to see all available options.
