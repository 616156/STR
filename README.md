# STR

STR is the publication name of the project originally developed as NeuroSep.
This repository contains the experiment source code, runtime configurations,
and utility tests.

The method freezes a language model and replaces one MLP mapping with a
matching pretrained sparse transcoder. The transcoder is trained with
target-on, protection-on, and control-off objectives. It is then frozen before
steering controllers are fitted. Internal identifiers retain `T` for the
original model, `F` for the pretrained transcoder replacement, and `S` for STR.

## Code layout

| Directory | Purpose |
| --- | --- |
| `experiment/v16_behavior_steering/` | Gemma model integration, transcoder replacement, and control primitives |
| `experiment/v167_supervised_tc/` | Supervised transcoder training for Gemma-3-4B |
| `experiment/v168_cross_model/` | Llama-3.1-8B and Gemma-3-12B training and evaluation |
| `experiment/v168_high_strength*/` | Fixed-strength steering evaluation and associated runtimes |
| `experiment/v168_mmlu/` | MMLU knowledge-retention evaluation |
| `experiment/general_capability_str/` | General-capability protection experiments |
| `experiment/llama_general_str_regularized/` | Two-stage Llama training variant |
| `experiment/review_*` and `experiment/reviewer*` | Strength sweeps, additional models, transfer, baseline comparisons, and diagnostics |
| `experiment/src/`, `experiment/scripts/`, `experiment/tests/` | Earlier implementations, shared utilities, and tests |
| `experiment/configs/` | Runtime configurations |

The versioned runtimes are retained because different experiments use different
model hooks and selection rules. They are not interchangeable implementations
of a single command-line application.

## Environment

Use a dedicated Python environment and install the dependencies needed by the
chosen experiment:

```bash
python -m pip install -r requirements.txt
```

The dependency list is a starting point for the retained research scripts, not
a new lockfile validated across all historical experiments. Training and model
evaluation require a CUDA-compatible PyTorch installation. Optional benchmark
adapters may need additional dependencies.

## Local assets and execution

This is a source-only repository. It does not include experimental results,
experiment proposal documents, datasets, cached activations, base-model weights,
pretrained transcoders, trained checkpoints, steering vectors, or optimizer
states. Third-party vendored packages and the original reproduction bundles
are also excluded.

Provide the base model, its matching transcoder, the required datasets and,
where applicable, the safety judge locally. Respect their upstream access and
license terms. Model-download and data-preparation scripts are retained as code;
their outputs must remain outside version control.

For the V16.8 training pipeline, the principal entry points are:

1. `experiment/v168_cross_model/prepare.py`
2. `experiment/v168_cross_model/run_experiment.py`

Configure `NEUROSEP_V168_MODEL` (`llama31_8b` or `gemma3_12b`),
`NEUROSEP_V168_OUT`, and `V168_GPUS` for that runtime. The preparation entry point
expects the original local frozen input assets; those assets are not recreated
by cloning this repository. Some engineering checks additionally refer to
local reference implementations and protocol metadata that are not shipped.

Several scripts retain the original `/home/hnyu/NeuroSep` paths, Python
interpreter locations, and GPU assignments. Review and adapt those settings
before running a selected experiment. Importing some scripts also initializes
paths or runtime state, so do not bulk-import them as a smoke test.

The test sources are under `experiment/tests/`; dependency and local-asset
requirements vary by test. This code export does not claim a fresh end-to-end
training or evaluation run.

## Repository contents

Computed metric and plotting routines are included where they are part of the
experiment code. Fixed historical result narratives are removed from this
export. Some optional report and audit utilities now read comparison tables
or manual review annotations from external JSON files instead of embedding
historical records in the source. Those inputs are not included. Generated
outputs belong in the ignored local output directories.

Historical `NeuroSep` names in modules, environment variables, and configuration
keys are retained for compatibility; the repository and method name is STR.
