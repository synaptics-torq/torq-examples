# OPUS-MT Translation Demo

Text translation with [OPUS-MT](https://huggingface.co/Helsinki-NLP) (MarianMT, 6 encoder +
6 decoder layers) using Torq VMFB models. The translation is
printed as it is decoded. At start-up you choose whether the model runs on the Torq NPU or on the
CPU, so the two can be compared on the same sentences.

| `--lang` | Translation | Source model | Parameters |
|---|---|---|---|
| `en-es` (default) | English to Spanish | [opus-mt-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) | 77M (base) |
| `en-zh` | English to Chinese (Simplified) | [opus-mt-en-zh](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh) | 77M (base) |
| `en-ja` | English to Japanese | [opus-tatoeba-en-ja](https://huggingface.co/Helsinki-NLP/opus-tatoeba-en-ja) | 77M (base) |
| `en-ko` | English to Korean | [opus-mt-tc-big-en-ko](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-ko) | 209M (big) |
| `ko-en` | Korean to English | [opus-mt-ko-en](https://huggingface.co/Helsinki-NLP/opus-mt-ko-en) | 77M (base) |

English to Korean uses the big model because there is no base one; it is licensed under CC-BY-4.0, the
others under Apache-2.0.

The Torq builds of all language pairs are in
[Synaptics/opus-mt-w8a8-torq](https://huggingface.co/Synaptics/opus-mt-w8a8-torq), one folder per pair.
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

This downloads the English to Spanish model to `models/Synaptics/opus-mt-w8a8-torq/en-es/`.
To add another language pair, run for example `python setup_demo.py en-zh` from the `opus_mt`
directory (the demo also downloads a missing pair on first use). Only the folders of the pairs you
ask for are downloaded, about 230 MB each (475 MB for `en-ko`).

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
  (390 ms, TTFT: 50 ms, 44.2 tok/s, NPU)
```

- `--lang en-zh`, `--lang en-ja`, `--lang en-ko` or `--lang ko-en` selects another language pair.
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
| Tokenizer, sentence splitting | CPU | `tokenizer.json`; a line is translated one sentence at a time, and a sentence longer than 64 tokens in several parts (see below). The Chinese model gets its target-language token (`>>cmn_Hans<<`, set in `opus_mt.json`) in front of every sentence |
| Token and position embedding lookup | CPU | `token_embeddings.npy`, `position_embeddings.npy` |
| Encoder | NPU | `encoder.vmfb`: one pass over 64 source tokens (shorter input is padded); outputs the cross-attention keys and values of every decoder layer |
| Decoder step | NPU | `decoder.vmfb`: one target token per call, up to 128 per pass; the attention caches stay on the device between calls |
| Token pick (greedy), detokenizer | CPU | `en-ko` has separate English and Korean vocabularies; its output is decoded with `target_tokenizer.json` |

Both networks are W8A8: 8-bit integer weights, and activations quantized to 8 bits at run time
(dynamic quantization, no calibration data). They run entirely on the NPU.

### Long sentences

The encoder takes 64 tokens, so a longer sentence is split into parts that fit, at clause boundaries
(comma, semicolon, colon, dash) and of about equal length, and the parts are translated one after
the other. Nothing is dropped, but each part is translated without the rest of the sentence, so the
wording at the joins can be less natural than in a single pass. If a part produces more than 128
output tokens, its translation is cut there and the demo prints a note.

With `--device cpu` the same two graphs (`encoder.onnx`, `decoder.onnx`) run in ONNX Runtime,
and the embedding lookup and token pick are unchanged.

## Performance

SL2610, greedy decoding, medians over 200 sentences per language pair (100 from the Tatoeba test
set, 100 from FLORES-200 devtest). The four base models measure the same:

| | NPU | CPU (same graphs, 2 threads) |
|---|---|---|
| Base models: time to first token | 50 ms | 230 ms |
| Base models: decode rate | 44 tok/s | 27 tok/s |
| Big model (`en-ko`): time to first token | 122 ms | 494 ms |
| Big model (`en-ko`): decode rate | 23 tok/s | 17 tok/s |

The NPU time to first token does not depend on the sentence length, because the encoder always
runs on 64 tokens. The CPU column runs those same fixed-size graphs; a CPU graph without padding
reaches the first token sooner on short sentences.

BLEU on the same sentences, Tatoeba / FLORES (Chinese with the `zh` tokenizer, Japanese and Korean
at character level):

| | NPU | CPU (same graphs) | fp32 model |
|---|---|---|---|
| English to Spanish | 54.7 / 27.3 | 54.7 / 28.7 | 54.1 / 28.1 |
| English to Chinese | 38.8 / 29.8 | 37.9 / 31.0 | 36.9 / 30.1 |
| English to Japanese | 26.7 / 26.7 | 26.7 / 28.6 | 25.6 / 27.6 |
| English to Korean | 36.7 / 42.0 | 36.5 / 41.4 | 36.5 / 42.3 |
| Korean to English | 33.0 / 17.2 | 33.4 / 18.0 | 33.6 / 18.1 |
