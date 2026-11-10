# Contributing to examples repository

## Types of examples

Each example belongs to one of the following task categories based on inputs and outputs:

- object_detection: extract bounding boxes of objects from an image
- keypoint_detection: extract keypoints of poses from an image
- face_recognition: extract bounding boxes of faces from an image
- text_generation: generate text based on a given text prompt
- image_text_to_text: generate text answers about a given image
- automatic_speech_recognition: transcribe audio to text
- feature_extraction: embed text, images, video and audio into vectors that can be compared and ranked

It is possible to add new task categories as needed. Category names are [Hugging Face task](https://huggingface.co/tasks) ids written with underscores (`text-generation` -> `text_generation`); `face_recognition` has no Hugging Face equivalent.

## Structure of an example

Each example lives in its own folder.

Examples are python scripts that run in its own virtual environment on the target system.

The virtual environment contains the packages listed in the top level `requirements.txt` file and the example's own `requirements.txt` file.

The examples can use the package `utils` in the top level directory that contains common utility functions.

An example folder must contain:

1. A `README.md` file that describes the example.
2. A `requirements.txt` file that lists the dependencies for the example. The dependencies must be pinned to specific versions.
3. A script `setup_demo.py` that downloads all the model files required for the example.
4. A script `src/infer.py` that allows to execute the example
5. A script `src/validate.py` that allows to validate the example output agains known correct results.
6. An `info.json` file that describes the example, including metadata such as the example name, description, and task category.

The setup demo_script entry point must use the `utils.model_setup.demo_main` function.

The setup module must expose a uniform entry point `setup(models=None, *, model_version=None, no_update=False, enable_prefill=False)`; the top-level `setup_demos.py` discovers demos from their `info.json` files and calls it. Demos without a batched prefill model accept and ignore `enable_prefill` (they also omit the `--with-batch-prefill` flag, which `demo_main` only adds for `supports_prefill=True`).

The infer script entry point must use the `utils.tasks.[task_category].infer_main` function.

The validate script entry point must use the `utils.tasks.[task_category].validate_main` function.

Every inference and validation script must call `utils.version.warn_if_runtime_mismatch()` at the start of its `main()`, right after logging is configured, so users are warned when the installed `torq-runtime` does not match the repo's `VERSION`. Setup entry points get this through `utils.model_setup.demo_main`.

The info file must be a valid JSON file and should include at least the following fields:

- `name`: the name of the example
- `description`: a one-sentence description of the example
- `task_category`: the task category the example belongs to
- `validation`: the Hugging Face datasets `src/validate.py` scores by default, each `{"dataset", "config", "split", "samples"}` (`config` and `split` for datasets read through the dataset viewer); the task category, or the demo's `validate.py`, must have a loader for each

Demos with a batched prefill model set `"batch_prefill": true`; `setup_demos.py --with-batch-prefill` tracks the extra model for those demos and warns for the rest.

The info file is used by the test framework to run appropriate tests for the example.

## Managed decoder caches

Read-only KV exports must share a rows axis and non-row dimensions, with at least one global cache output shorter than its input to identify the layout and global context capacity. Shorter KV inputs are sliding-layer rings: the runner writes absolute position `p` to slot `p % capacity`, and the exported attention mask must use the same slot order. Non-KV states must be distinguishable by their non-row dimensions or rank; full-size state outputs replace their inputs. Shape detection relies on this export layout contract.

Batched prefill chunks must be smaller than the global context capacity and must fit every KV cache, including sliding rings. A chunk may equal a ring's capacity. Loading rejects unsupported sizes before inference. Cache rollover uses reset and token replay to preserve rotary positions.

`ManagedSelfAttnCacheRunner` composes one `CacheBase` object per cache from `utils.inference_cache`. `FullStateCache` replaces full-state outputs, including conv states; `ReadOnlyKVCache` writes new rows and uses a `ring` flag for modulo slots. The runner validates every output before updating any cache and submits row copies in one command buffer. Prefill and decode share cache objects, so replacing a tensor, resetting or restoring remains visible to both. Cache sharing checks tensor shapes, dtypes and update policies; snapshots remain lists of host arrays.

## Adding a new task category

To add a new task category:

1. Create a new folder for the task category under `utils/tasks/`.
2. Inside the new folder, create an `__init__.py` file to make it a Python package.
3. Implement the `infer_main` and `validate_main` functions.
4. Add at least one test in the `tests/tasks/[task_category]/` folder for the new task category.

The tests are run on the host, in an environment where a torq-compiler wheel is installed. They
run compilation of models in an appropriate environment for each example 
(see `requirements_compile.txt`) and setup and execute the examples in a target board
using the `torq.utils.boards` tooling.

Tests have two phases:

1. Setup phase: upload example to the target board and run any necessary setup commands, then 
   download all assets required for the test ( input data, expected results).
2. Execution phase: run the inference for the test on the target board and compare the output against the expected results.

Tests rely on the command line interface provided by the example scripts to execute the setup and validation phases.

The execution phase outputs a PASS/FAIL result based on some criteria (e.g. comparison with expected results) and
performance metrics in the following format:

```json
{
   "metrics":  [
     {"name": "time_to_first_token", "description": "Time taken to generate the first token", "unit": "ns"},
     {"name": "tokens_per_second", "description": "Generated answer tokens divided by the time taken to generate them", "unit": "hz"},
     {"name": "cpu_load", "description": "CPU load during demo execution", "unit": "percent"},
     {"name": "npu_load", "description": "NPU load during demo execution", "unit": "percent"}
   ],
   "measurements" : {
     "time_to_first_token": 100, "tokens_per_second": 10, "cpu_load": 10, "npu_load": 90
    }
}
```

where unit is one of:

- `ns` (nanoseconds)
- `hz` (rates)
- `percent` (percentage)
- `bytes` (memory usage)
