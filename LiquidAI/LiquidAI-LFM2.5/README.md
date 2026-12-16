# LFM2.5 (LiquidAI) LLM Demo

Interactive text chat with LiquidAI **LFM2.5** using a Torq VMFB.

## Setup

See repo [README.md](../README.md) for installing the virtual environment and base dependencies.

Enter the demo directory. Install its dependencies. Jump back to the repo root.

```sh
cd LiquidAI/LiquidAI-LFM2.5
pip install -r requirements.txt
cd ..
```

From the repo root — downloads the model from HuggingFace (230M by default;
`350m` and the w8a8 SL2619 builds `230m-w8a8`/`350m-w8a8` are also available
via the demo's own `setup_demo.py`):

```sh
python setup_demos.py LiquidAI-LFM2.5
```

The model version defaults to the one matching this repo's `VERSION` file (see the
[repo README](../../README.md) for the versioning scheme); `setup_demos.py` and the demo's
`setup_demo.py` both support `--model-version` to pin a specific release tag and `--no-update`
to skip model tracking entirely.

This fetches the artifacts from
[`Synaptics/LiquidAI-LFM2.5-230M`](https://huggingface.co/Synaptics/LiquidAI-LFM2.5-230M)
into `models/Synaptics/LiquidAI-LFM2.5-230M/`:

```
models/Synaptics/LiquidAI-LFM2.5-230M/
├── transformer.vmfb           ← decoder body (hidden output, 256-token KV cache)
├── lm_head.vmfb               ← standalone lm_head (hidden -> logits; skipped during prefill)
├── token_embeddings.npy       ← CPU-side embedding LUT
├── config.json
└── tokenizer.json
```

> [!NOTE]
> Legacy deployments of `body.vmfb` + `lm_head.vmfb` (or the fused
> `model.vmfb`) still run; the demo picks whichever file set is present.

> [!NOTE]
> The `230m-w8a8`/`350m-w8a8` models come from the
> [`LiquidAI-LFM2.5-*-w8a8-torq`](https://huggingface.co/Synaptics/models?search=LFM2.5-w8a8)
> repos (the SL2619 w8a8 builds).

## Running

To run a local torq-tools export, see [Run a local batch-prefill export](../../README.md#run-a-local-batch-prefill-export). The demo automatically uses the chunk sizes from a dynamic `transformer.vmfb`.

The decoder is split into a **body** (decoder minus lm_head → hidden state) and a
standalone **lm_head** (hidden → logits). The `[1024, 65536]` lm_head MatMul
only produces logits, so it runs only when a token is sampled (the
last prefill token + each decode step) and is **skipped during prefill**:

```sh
cd LiquidAI/LiquidAI-LFM2.5
python src/infer.py \
  -m ../../models/Synaptics/LiquidAI-LFM2.5-230M/transformer.vmfb \
  --instruct-model
```

`-m` is the **body** vmfb; the standalone `lm_head.vmfb` next to it is picked
up automatically (`--lm-head PATH` to point elsewhere, `--no-lm-head` to run a
fused build that emits logits directly). Multi-turn chat loop — type `exit` or
`quit` to stop; press <kbd>Ctrl</kbd>+<kbd>C</kbd> / <kbd>Ctrl</kbd>+<kbd>D</kbd>
to interrupt an in-flight answer. Stats print per answer as
`(<total_ms>, TTFT: <ms>, <tok/s>)`. `--instruct-model` enables the ChatML chat
format + system-prompt warm-up (drop it for a base/completion model). Run
`python src/infer.py -h` for all options.

> The demo defaults to the DMA/dmabuf allocator with device I/O enabled. Use
> `--tda cpu` to run with the CPU allocator, or `--no-device-io` to pass user
> inputs as NumPy arrays.

> [!IMPORTANT]
> Torq v3.0.0 removes support for separate fixed-size `transformer_prefill.vmfb` models. The regular `transformer.vmfb` now supports dynamic batch sizes. Use `--no-batch-prefill` to force single-token prefill.

## Model notes

LFM2.5 combines depthwise 1D convolution and attention. The 230M build has 8 convolution blocks and 6 attention blocks. The 350M build has 9 convolution blocks and 7 attention blocks. At context capacity 256, the 230M build keeps convolution state of shape `[1, 1024, 3]` and a per-layer KV cache of shape `[1, 16, 256, 64]` in symbolic exports. Single-token exports use `[1, 256, 16, 64]`. The runner infers the cache row axis from the VMFB signature.

The symbolic 230M decoder takes `token_embedding` of shape `[1, S, 1024]` and `position_ids` of shape `[1, 1]`, followed by the per-layer cache inputs. The runner reads the supported values of `S` from VMFB reflection. For single-token exports that take an `attention_mask` input, the runner fills it with ones at the compiled context capacity.

The runner (`src/runner.py`) is a thin subclass of the shared
[`DecoderOnlyLLMRunner`](../../utils/llm.py); it only supplies the LFM2.5 ChatML
chat format, system-prompt warm-up, and stop conditions. Its
`ManagedSelfAttnCacheRunner` cache manager is agnostic to what each cached
tensor is — it zero-inits every per-layer cache from the model's input-shape
metadata and shuttles each present output back to its past input — so the
*mixed* conv/KV caches thread correctly with no special-casing (board-verified
bit-coherent against the fp32 reference). From v2.4.0 the attention layers only
read their KV caches and output the step's new rows (`[1, 1, 16, 64]` per
decode step, `[1, 64, 16, 64]` per prefill chunk); the cache manager copies them
into the cache at the step position, and still replaces the conv states whole.

The token-embedding lookup is done on the CPU from `token_embeddings.npy`; the
VMFB takes the embedded vector `[1, 1, 1024]` as input 0 (not `input_ids`).

This example is a redistribution of a model created by **Liquid AI, Inc.**,
licensed under the **LFM Open License v1.0**.

> [!NOTE]
> The sliding-window KV shift (`--kv-cache-window` / `shift_kv`) is left off for
> LFM2.5: it slices a KV sequence axis, which is not safe for the rank-3 conv
> caches. Generation stops at the 256-token cache limit instead of shifting;
> normal short chat turns are unaffected.
