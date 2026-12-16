# Gemma 3 Demo

Interactive chat with Gemma 3 270M using Torq VMFB models.

## Setup

See repo [README.md](../README.md) for installing the virtual environment and base dependencies.

Enter the demo directory. Install its dependencies. Jump back to the repo root.

```sh
cd gemma3
pip install -r requirements.txt
cd ..
```

From the repo root, run:

```sh
python setup_demos.py gemma3
```

This downloads the default model, `instruct-int4-gptq`, to: `models/Synaptics/gemma-3-270-GPTQ-int4-it-torq/`

The demo has three models:

| Name | Hugging Face repo | Model |
|---|---|---|
| `instruct-int4-gptq` (default) | `Synaptics/gemma-3-270-GPTQ-int4-it-torq` | Instruct, INT4 weights (GPTQ, block size 32) |
| `instruct` | `Synaptics/gemma-3-270m-it-torq` | Instruct |
| `base` | `Synaptics/gemma-3-270m-torq` | Base |

To set up another model, give its name to the demo's setup:

```sh
cd gemma3
python setup_demo.py instruct
```

By default the demo downloads the model version matching this repo's `VERSION` file (see the
[repo README](../README.md) for the versioning scheme). To pin a specific release tag instead, use:

```sh
cd gemma3
python setup_demo.py --model-version v3.0.0
```

A pinned version is kept in sync with its own tag but never upgraded. `--no-update` skips model tracking entirely (no `.manifest.json`), at your own risk.

## Running

Run the demo from the `gemma3` directory:

```sh
cd gemma3
python src/infer.py
```

`-m`/`--model` defaults to the model downloaded during setup, and instruct (chat template) mode is enabled automatically when that default is an instruct model. Pass `-m` to use a different (e.g. a custom HF repo) model instead, and add `--instruct-model` when that model is an instruct model.

> [!NOTE]
> The demo defaults to the DMA/dmabuf allocator with device I/O enabled. Use `--tda cpu` to run with the CPU allocator, or `--no-device-io` to pass user inputs as NumPy arrays.

> [!IMPORTANT]
> Torq v3.0.0 removes support for separate fixed-size `transformer_prefill.vmfb` models. The regular `transformer.vmfb` now supports dynamic batch sizes. Use `--no-batch-prefill` to force single-token prefill.

Type `exit` or `quit` to stop the chat session. While an answer is being generated, press <kbd>Ctrl</kbd> + <kbd>C</kbd> or <kbd>Ctrl</kbd> + <kbd>D</kbd> to interrupt it and return to the prompt.

When the KV cache fills, the sliding window keeps the system prompt and re-prefills up to `--kv-cache-window N` recent tokens at their new positions (default: 2). It retains fewer history tokens when needed to fit the next prompt or generation step. Re-prefilling adds work at rollover, but keeps the cached keys' position encodings correct. With `--no-kv-cache-window`, generation stops at capacity and a later prompt starts a fresh conversation when it no longer fits.

Run `python src/infer.py -h` to see all available inference options.

## Validation

Gemma 3 includes a validation script for text translation datasets. For example:

```sh
cd gemma3
python src/validate.py --max-samples 10
```

Run `python src/validate.py -h` to see all available validation options.

## Build the model

Use the current torq-tools exporter to build Gemma 3 270M instruct with the GPTQ checkpoint from `Synaptics/gemma-3-270-GPTQ-int4-it-torq`.

```sh
torq-export-model gemma3 --instruct-model --trim-vocab
```

The command writes `transformer.vmfb`, `lm_head.vmfb.trim` and the host files to `models/google/gemma-3-270m-it/export/trim/split_lm_head/quantized/static/compiled/`. With a compiler that supports dynamic batched prefill, the decoder handles both prefill and decode. Follow the [local export setup](../README.md#run-a-local-batch-prefill-export), then run from the board's examples root:

```sh
python gemma3/src/infer.py -m /path/to/bundle/transformer.vmfb --instruct-model --no-refresh
```
