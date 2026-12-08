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
| `instruct-int4-gptq` (default) | `Synaptics/gemma-3-270-GPTQ-int4-it-torq` | Instruct, INT4 weights (GPTQ, block size 32), separate LM head (`transformer.vmfb`, `lm_head.vmfb.trim`), no batched prefill model |
| `instruct` | `Synaptics/gemma-3-270m-it-torq` | Instruct, with a batched prefill model |
| `default` | `Synaptics/gemma-3-270m-torq` | Base (pre-trained), with a batched prefill model |

To set up another model, give its name to the demo's setup:

```sh
cd gemma3
python setup_demo.py instruct
```

By default the demo downloads the model version matching this repo's `VERSION` file (see the
[repo README](../README.md) for the versioning scheme). To pin a specific release tag instead, use:

```sh
cd gemma3
python setup_demo.py --model-version v2.3.0
```

A pinned version is kept in sync with its own tag but never upgraded. `--no-update` skips model tracking entirely (no `.manifest.json`), at your own risk.

By default setup does **not** download the optional batched prefill model. To also fetch and track `transformer_prefill.vmfb`, pass `--with-batch-prefill`:

```sh
cd gemma3
python setup_demo.py --with-batch-prefill
```

`transformer_prefill.vmfb` is an extra model, so it uses more memory, and its prompt-chunk size is fixed to 64 tokens. It is a no-op with a warning for repos that have no prefill model. Re-running setup without the flag removes it from tracking (the local file is kept but no longer checked or refreshed).

## Running

Run the demo from the `gemma3` directory:

```sh
cd gemma3
python src/infer.py
```

`-m`/`--model` defaults to the model downloaded during setup. The default model uses its chat template automatically. When you supply an instruct model with `-m`, also pass `--instruct-model`.

> [!NOTE]
> The demo defaults to the DMA/dmabuf allocator with device I/O enabled. Use `--tda cpu` to run with the CPU allocator, or `--no-device-io` to pass user inputs as NumPy arrays.

> [!TIP]
> When the model directory contains a `transformer_prefill.vmfb` (a fixed-size batched prefill model exported alongside `transformer.vmfb`), the demo picks it up automatically: complete prompt chunks run through the prefill model and only the final prompt unit uses the LM head, so time-to-first-token drops sharply.
> Any prompt remainder and all generated tokens still use `transformer.vmfb`, and both paths share the same KV cache. Use `--batch-prefill-model PATH` to point at a specific prefill model, or `--no-batch-prefill-model` to force single-token prompt prefill.

Type `exit` or `quit` to stop the chat session. While an answer is being generated, press <kbd>Ctrl</kbd> + <kbd>C</kbd> or <kbd>Ctrl</kbd> + <kbd>D</kbd> to interrupt it and return to the prompt.

When the KV cache fills, the sliding window keeps the system prompt and re-prefills up to `--kv-cache-window N` recent tokens at their new positions (default: 2). It retains fewer history tokens when needed to fit the next prompt or generation step. Re-prefilling adds work at rollover, but keeps the cached keys' position encodings correct. With `--no-kv-cache-window`, generation stops at capacity and a later prompt starts a fresh conversation when it no longer fits. An answer stops after the window has rolled `--max-cache-rolls N` times during it (default: 3), so a model that never emits an end-of-turn token cannot generate forever.

Run `python src/infer.py -h` to see all available inference options.

## Validation

`src/validate.py` runs the model with greedy decoding on 50 PIQA questions ([baber/piqa](https://huggingface.co/datasets/baber/piqa); Gemma 3 270M reports PIQA on its model card): each asks which of two solutions achieves a goal, and the answer passes when it picks the labelled one:

```sh
cd gemma3
python src/validate.py
```

The translation modes score OPUS-100 English to Spanish ([Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)) instead: `--mode bleu` (corpus BLEU-4) or `--mode teacher-forced` (next-token accuracy); `--config es-en` translates the other way. They record the `bleu` or `token_accuracy` metric:

```sh
python src/validate.py --mode bleu --samples 10
```

The rows are downloaded from Hugging Face on the first run and cached under `$MODELS/datasets/` (copy that folder to a board without network access). The data is not part of this repository: check the dataset card for its license and terms of use. `--dataset`, `--config`, `--split` and `--samples` select other data (the defaults are the `validation` list in `info.json`).

The script prints each item's result and the overall accuracy; `--metrics-out` records it as the `accuracy` metric next to the performance metrics of `src/infer.py`. There is no pass mark: the score is there so you can weigh accuracy against speed (e.g. between model variants). Run `python src/validate.py -h` to see all available validation options.

## Build the model

The instruct model on Hugging Face (`Synaptics/gemma-3-270-GPTQ-int4-it-torq`)
comes from one [torq-tools](https://github.com/synaptics-torq/torq-tools) command
(see its `src/torq/models/gemma3/README.md`):

```sh
torq-export-model gemma3 --instruct-model --trim-vocab
```

The command quantizes the weights to INT4 with the GPTQ checkpoint of the model
repository and compiles with the stream-schedule prefetch. It writes
`transformer.vmfb`, `transformer_prefill.vmfb`, `lm_head.vmfb.trim` and the host
files to `models/google/gemma-3-270m-it/export/trim/split_lm_head/quantized/static/compiled/`.
Copy that directory to the board and pass its `transformer.vmfb` with `-m` to
use your own build. The demo picks up `transformer_prefill.vmfb` (see the tip
in [Running](#running)).
