# Speaker Diarization Demo

This demo finds who spoke when in a WAV file, and what each speaker said.
All three models run on the NPU of the SL2610:

- **MelFastDiaPer v8** (`mel_fast_diaper_v8_bf16_sl2610.vmfb`, 18.6 M parameters, bf16) finds up to 3 local speakers in each 10 s chunk, and also the speech. The demo does not use a separate VAD.
- **RedimNet** (`Redimnet2_b0-vox2-lm`, 1.4 M parameters, bf16, 2 s input) makes a 192-value speaker embedding.
- **Moonshine streaming tiny** transcribes each speaker turn (see [moonshine_streaming](../moonshine_streaming/README.md)).

MelFastDiaPer v8 is our replacement for the pyannote segmentation-3.0 model. It has the same
7-class powerset output, but its input is a log-mel filterbank and its output has 500 frames
of 20 ms. We trained it on about 451 hours of meeting audio that is safe for commercial use.
On the AMI benchmark it is more accurate than segmentation-3.0 (see [Accuracy](#accuracy)).
The demo can still use segmentation-3.0 as an ONNX model on the CPU.

## How it works

The algorithm is the one of pyannote/speaker-diarization-3.1:

1. The segmentation model runs on 10 s chunks with a 2 s step. Each chunk gets up to 3 local speakers. Two of them can speak at the same time.
2. RedimNet embeds the speech of each local speaker in each chunk. It uses the samples where that speaker speaks alone, in up to 5 inputs of 2 s.
3. Centroid-linkage clustering groups the embeddings into speakers. Then each local speaker of each chunk goes to the nearest speaker, with one speaker per local speaker in a chunk.
4. The chunks go back on the timeline of the file. Runs of one speaker become turns.
5. Moonshine transcribes each turn. A turn that is longer than the Moonshine memory (about 4.6 s) is cut at its quietest point.

For MelFastDiaPer v8, `src/melseg.py` computes the log-mel input on the CPU (80 mel bins,
25 ms window, 10 ms hop), with NumPy only. `src/segments.py` uses the frame grid of the model
output: 500 frames of 20 ms for v8, or 589 frames for segmentation-3.0.

The models run in helper processes (`src/run_model.py`). A model can need a
different Python environment than Moonshine: ONNX Runtime for an `.onnx` model,
or another Torq runtime for a `.vmfb` model. The NPU serves one process at a
time, so each helper finishes before the next model loads.

## Accuracy

Diarization error rate (DER) on the AMI test set (16 meetings, full length), with no collar
and with overlapped speech scored. Lower is better. IHM is the headset mix, and SDM is one
distant microphone.

| Segmentation model | Step | DER IHM | DER SDM |
|---|---|---|---|
| **MelFastDiaPer v8** | 1 s | **16.4 %** | **20.5 %** |
| MelFastDiaPer v8 | 2 s (default) | 17.4 % | 20.8 % |
| segmentation-3.0 | 1 s | 17.0 % | 21.9 % |
| pyannote/speaker-diarization-3.1 (its model card) | – | 18.8 % | 22.4 % |

- The figures come from a host, with cluster threshold 0.6 and without the turn joins of
  `--max-gap` and `--min-turn`. The default turn settings of the demo add about 0.4 points.
- The v8 figures use the bf16 model output on a GPU. On the SL2610, the v8 VMFB gives the
  same class in 99.8 % of the frames.
- When the number of speakers is known (`--num-speakers`), the DER of v8 at a 1 s step is
  16.6 % (IHM) and 21.2 % (SDM).

Live mode (`src/stream.py`, 2 s step, 3 s delay) on the same full AMI test meetings, for the
speakers as first shown and after the corrections:

| Segmentation model | DER IHM | DER SDM |
|---|---|---|
| **MelFastDiaPer v8** | 21.7 % → **17.2 %** | 26.2 % → **20.5 %** |
| segmentation-3.0 | 22.3 % → 17.2 % | 27.1 % → 22.4 % |

## Setup

1. Download the Moonshine model:

   ```sh
   python setup_demos.py moonshine_streaming
   ```

2. Get a RedimNet VMFB for the 2 s input (`1x32000xbf16` in, `1x192xbf16` out, function `main_graph`).

3. Get the segmentation model:
   - **MelFastDiaPer v8** (default): the VMFB `mel_fast_diaper_v8_bf16_sl2610.vmfb`, with input
     `1x1x80x1024` (log-mel, 1000 valid frames) and output `1x512x7` (500 valid frames).
     It needs a Torq runtime from `main` 55960a1 or newer.
   - **segmentation-3.0** (optional, CPU): an ONNX file with input `x` (`1x1x160000` float32)
     and output `1x589x7`. The helper Python needs `onnxruntime` (`--seg-python`).

## Running

```sh
cd speaker_diarization
PYTHONPATH=/path/to/torq-runtime python src/diarize.py --wav /path/to/conversation.wav \
    --seg-model /path/to/mel_fast_diaper_v8_bf16_sl2610.vmfb \
    --seg-python $(command -v python) --seg-pythonpath /path/to/torq-runtime \
    --embed-model /path/to/Redimnet2_b0-vox2-lm_bf16_sl2610.vmfb --verbose
```

`PYTHONPATH` sets the Torq runtime for Moonshine in the main process. The helper processes
remove `PYTHONPATH`. `--seg-pythonpath` and `--embed-pythonpath` give them a runtime again.

For segmentation-3.0 on the CPU, use `--seg-model /path/to/segmentation-3.0_static.onnx`
and `--seg-python /path/to/python-with-onnxruntime`.

Example output (SL2610, 30 s file with 2 speakers, MelFastDiaPer v8, `--num-speakers 2`):

```
[00:06.7 - 00:14.6] Speaker 1: Hello? Hello? Oh, hello, I didn't know you were there. I needed to die. You know, I heard of the, this is Diane in New Jersey.
[00:14.4 - 00:18.6] Speaker 2: Yeah, and I'm Sheila and Texas, originally from Chicago. Oh, I'm...
[00:18.1 - 00:21.8] Speaker 1: Oh, I'm originally from Chicago also. I'm in New Jersey now, though.
[00:21.8 - 00:28.5] Speaker 2: Well, there's not much difference, at least. So, you know, they all call me a Yankee down here, so I'll look at the thing.
[00:28.0 - 00:30.0] Speaker 1: Oh, I don't hear that in New Jersey now.

[verbose] diarization 9.9s (incl. model loads), transcription 9.3s, RTF 0.64x over 30.0s audio
```

Without `--num-speakers`, v8 finds 4 speakers in this short file (3 with `--cluster-threshold 0.7`).
See the `--cluster-threshold` option.

On the SL2610, v8 takes about 0.52 s for each 10 s chunk on the NPU (segmentation-3.0 takes
about 0.35 s on the CPU). RedimNet takes about 0.05 s for each input.

## Live mode (streaming)

`src/stream.py` gives the speakers and the text while the audio arrives, with a fixed delay.
The audio arrives in steps of `--seg-step` (default 2 s). Each step:

1. The segmentation model runs on the last 10 s. MelFastDiaPer v8 runs on the NPU in the main
   process. segmentation-3.0 runs in a helper process on the CPU.
2. RedimNet embeds the local speakers of that window.
3. The clustering runs again on all windows so far. The frames that are `--latency` s old
   (default 3 s) become final.
4. Moonshine transcribes each turn while its frames become final, and shows a text preview.

A new clustering can change the speakers of older turns. The output then shows the correction.

```sh
cd speaker_diarization
PYTHONPATH=/path/to/torq-runtime python src/stream.py --wav meeting.wav --realtime \
    --seg-model /path/to/mel_fast_diaper_v8_bf16_sl2610.vmfb \
    --seg-python $(command -v python) --seg-pythonpath /path/to/torq-runtime \
    --embed-model /path/to/Redimnet2_b0-vox2-lm_bf16_sl2610.vmfb -m /path/to/moonshine-model-dir
```

`--realtime` feeds the WAV file at the speed of real time, as from a microphone. `--json` prints
one JSON event on each line (`start`, `tick`, `segments`, `history`, `partial`, `turn`, `relabel`,
`done`). The web page uses these events.

On the SL2610 with v8, the live mode keeps up with the audio. On 10 AMI clips of 60 s, the
largest lag behind the audio was 0.25 s. Moonshine uses most of the time.
The live mode uses a clustering threshold that is 0.1 higher in the first 10 minutes than the
`--cluster-threshold` value, because a short stream has few embeddings.

## Web page

`web/server.py` serves a page on the local network. The page runs a clip in one of two modes:

- "Whole clip" runs `src/diarize.py` on the full clip.
- "Live stream" runs `src/stream.py --realtime --json`. The page shows the speakers and the text
  while they arrive, and the delay. After the run, the page plays the stream again in step with
  the audio.

The page shows a speaker timeline, the text of each turn, audio playback and the time on the board.
When the clip has reference turns, the page also shows the diarization error rate (DER). In
live mode, it shows the DER of the speakers as first shown and after the corrections.
`--seg-name` sets the model name on the page (for example `"MelFastDiaPer v8"`).

The clips folder holds the WAV files and a `clips.json` file. Each entry has `id`, `file`,
`excerpt`, `mic` (`ihm` or `sdm`), `mic_label`, `duration`, the reference turns `ref`
(`[start s, end s, person index]`) and `ref_names`. The optional `ref_text` has the reference
utterances (`[start s, end s, person index, text]`). With it, the page shows the reference text
next to the board text, and the word error rate (WER). The server needs only the Python standard library.

```sh
cd speaker_diarization
PYTHONPATH=/path/to/torq-runtime python web/server.py --clips /path/to/clips \
    --seg-model /path/to/mel_fast_diaper_v8_bf16_sl2610.vmfb --seg-name "MelFastDiaPer v8" \
    --seg-python $(command -v python) --seg-pythonpath /path/to/torq-runtime \
    --embed-model /path/to/Redimnet2_b0-vox2-lm_bf16_sl2610.vmfb -m /path/to/moonshine-model-dir
```

Then open `http://<board address>:8000/`. Only one run can be active at a time. Finished results
are kept in `results.json` in the clips folder, so a clip shows again at once. "Run again"
makes a new run.

## Options

- `--num-speakers N` sets the number of speakers. Without it, `--cluster-threshold` (default 0.6, tuned on AMI meetings) sets when clusters stop to merge. Decrease it to find more speakers, and increase it to find fewer. Short files (less than 1 minute) can need 0.7 to 0.8, mostly with v8.
- `--min-cluster-size` sets the smallest cluster (default 20 / `--seg-step`). A smaller cluster joins the nearest large cluster.
- `--seg-step` sets the step between the 10 s chunks (default 2 s). A 1 s step gives the best DER (about 1 point better on AMI IHM with v8), but the segmentation model runs two times as often.
- `--max-pieces` sets the most RedimNet inputs for one local speaker in one chunk (default 5).
- `--max-gap` (default 0.5 s) joins two turns of one speaker when the pause between them is shorter. `--min-turn` (default 0.3 s) removes shorter turns. Set both to 0 for the pyannote output.
- `--seg-python`, `--seg-pythonpath`, `--embed-python` and `--embed-pythonpath` select the Python and runtime for the helper processes.
- `--tda cpu|dmabuf` selects the device allocator for the NPU models (default dmabuf).
- `--verbose` prints the helper output and a timing summary.

## Limits

- `src/diarize.py` processes a complete file. `src/stream.py` streams a WAV file; it has no
  microphone input yet.
- In live mode, the clustering runs again on all windows at each step, so its time grows with the
  length of the stream.
- With the default threshold, v8 can find too many speakers in short files. Use
  `--num-speakers` or a higher `--cluster-threshold`.
- The v8 pipeline has 20.0 M parameters (about 40 MB in bf16). pyannote 3.1 has about 8.1 M.
- A chunk can have at most 3 speakers, and a frame at most 2.
- The clustering time grows quickly with the file length. A 40-minute meeting needs a few seconds on a host CPU.
