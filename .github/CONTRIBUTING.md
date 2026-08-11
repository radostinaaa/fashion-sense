# Contributing

This is a personal course project, but if you have found it useful and want to fix something, add an
experiment, or ask a question — you are welcome. Here is how the repo is set up.

## Getting started

```bash
pip install -r requirements.txt
pip install -e .
```

A CUDA GPU is optional. Everything falls back to CPU, though the training scripts will be slower.

## Running the tests

```bash
pytest
```

187 tests. They run in a few seconds with no GPU required. The `--slow` markers are excluded by
default; they train small models and take tens of seconds each:

```bash
pytest -m slow
```

## Running an experiment

The numbered scripts in `scripts/` are the entry points. Each one writes JSON to
`artifacts/results/` and predictions to `artifacts/preds/`. The notebook reads those files:

```bash
python scripts/01_prepare_data.py      # download + data quality audit (run this first)
python scripts/02_run_baselines.py     # classical ML reference points
python scripts/03_train_deep.py        # the architecture ladder + seed study
python scripts/04_ablations.py         # component ablation
python scripts/05_generative.py        # conditional VAE and GAN
python scripts/06_lowdata_study.py     # cold-start experiment
python scripts/07_downstream.py        # search, calibration, robustness, t-SNE
python scripts/08_followup_rotation.py # follow-up on the ablation surprise
```

## Adding a new experiment

1. Write a new `scripts/NN_name.py` following the same pattern: load the dataset, run the
   experiment, write a JSON to `artifacts/results/`, save predictions to `artifacts/preds/`.
2. Add the corresponding visualisation in `src/fashionsense/viz.py` if you want it in the notebook.
3. Write at least one unit test in `tests/` for any new library code.

## Code style

`ruff` is configured at line-length 100, target Python 3.10:

```bash
ruff check src/ tests/ scripts/
```

Type annotations follow PEP 604 (`X | Y` unions, `from __future__ import annotations` in every
file).

## Opening a pull request

There is no formal template. A short description of what changed and why is enough. If you are
fixing a bug or a wrong result, please add a test that would have caught it.
