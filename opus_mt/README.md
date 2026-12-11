# OPUS-MT Translation Demo

English text translation with [OPUS-MT](https://huggingface.co/Helsinki-NLP) (MarianMT, 6 encoder +
6 decoder layers, about 77M parameters, Apache-2.0) using Torq VMFB models. The translation is
printed as it is decoded. At start-up you choose whether the model runs on the Torq NPU or on the
CPU, so the two can be compared on the same sentences.

| `--lang` | Translation | Source model | Torq model |
|---|---|---|---|
| `en-es` (default) | English to Spanish | [opus-mt-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) | `Synaptics/opus-mt-en-es-w8a8-torq` |
| `en-zh` | English to Chinese (Simplified) | [opus-mt-en-zh](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh) | `Synaptics/opus-mt-en-zh-w8a8-torq` |

The models are built for the SL2610.

## Setup

See repo [README.md](../README.md) for installing the virtual environment and base dependencies.

Enter the demo directory. Install its dependencies. Jump back to the repo root.

```sh
cd opus_mt
pip install -r requirements.txt
cd ..
```

From the repo root, run:

```sh
python setup_demos.py opus_mt
```

This downloads the English to Spanish model to `models/Synaptics/opus-mt-en-es-w8a8-torq/`.
To add English to Chinese, run `python setup_demo.py en-zh` from the `opus_mt` directory (the demo
also downloads a missing model on first use).

By default the demo downloads the model version matching this repo's `VERSION` file (see the
[repo README](../README.md) for the versioning scheme). To pin a specific release tag instead, use:

```sh
cd opus_mt
python setup_demo.py --model-version v2.3.0
```

A pinned version is kept in sync with its own tag but never upgraded. `--no-update` skips model tracking entirely (no `.manifest.json`), at your own risk.

## Running

Run the demo from the `opus_mt` directory:

```sh
cd opus_mt
python src/infer.py
```

```
Run on:
  1) NPU  (Torq NPU)
  2) CPU  (ONNX Runtime on the Arm cores)
Choose [1]: 1
English to Spanish translation.
Type a sentence in English and press Enter. :npu / :cpu switch device, Ctrl+D exits.
> The meeting has been moved to next Tuesday at three in the afternoon.
La reunión se ha trasladado al próximo martes a las tres de la tarde.
  (364 ms, TTFT: 46 ms, 47.1 tok/s, NPU)
```

- `--lang en-zh` translates to Chinese instead of Spanish.
- `--device npu` or `--device cpu` skips the question.
- Sentences given on the command line are translated and the demo exits:
  `python src/infer.py --device npu "Where is the nearest train station?"`
- `:npu` and `:cpu` reload the model on the other device in the same session.

After each translation the demo prints the total time, the time to the first token (TTFT:
tokenizer, encoder and first decoder step) and the decode rate of the remaining tokens.

> [!NOTE]
> The demo defaults to the DMA/dmabuf allocator and automatically uses device-backed I/O. Use `--tda cpu` to run with host NumPy inputs, or `--device-io` to explicitly enable device-backed I/O with another allocator.

Run `python src/infer.py -h` to see all available inference options.

## How it runs

| Stage | Where | Notes |
|---|---|---|
| Tokenizer, sentence splitting | CPU | `tokenizer.json`; a line is translated one sentence at a time. The Chinese model gets its target-language token (`>>cmn_Hans<<`, set in `opus_mt.json`) in front of every sentence |
| Token and position embedding lookup | CPU | `token_embeddings.npy`, `position_embeddings.npy` |
| Encoder | NPU | `encoder.vmfb`: one pass per sentence over 64 source tokens (shorter input is padded, longer input is truncated); outputs the cross-attention keys and values of every decoder layer |
| Decoder step | NPU | `decoder.vmfb`: one target token per call; the attention caches stay on the device between calls |
| Token pick (greedy), detokenizer | CPU | |

Both networks are W8A8: 8-bit integer weights, and activations quantized to 8 bits at run time
(dynamic quantization, no calibration data). They run entirely on the NPU.

With `--device cpu` the same two graphs (`encoder.onnx`, `decoder.onnx`) run in ONNX Runtime,
and the embedding lookup and token pick are unchanged.

## Performance

SL2610, greedy decoding, medians over 200 sentences per language pair (100 from the Tatoeba test
set, 100 from FLORES-200 devtest):

| | NPU | CPU (same graphs, 2 threads) |
|---|---|---|
| Time to first token | 46 ms | 219 ms |
| Decode rate | 47.7 tok/s | 32.1 tok/s |
| English to Spanish, BLEU Tatoeba / FLORES | 54.7 / 27.2 | 54.7 / 28.6 |
| English to Chinese, BLEU Tatoeba / FLORES | 38.8 / 29.8 | 37.9 / 31.0 |

The timings are those of the Spanish model; the Chinese model has the same size and measures the
same (46 ms, 47.8 tok/s on the NPU). The NPU time to first token does not depend on the sentence
length, because the encoder always runs on 64 tokens. The CPU column runs those same fixed-size
graphs; a CPU graph without padding reaches the first token sooner on short sentences. The fp32
models score 54.1 / 28.1 (Spanish) and 36.9 / 30.1 (Chinese) BLEU on the same sentences.
