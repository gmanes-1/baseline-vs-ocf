# Baseline vs OCF

This repository contains the original supplementary-model and ordinal conditional function (OCF) workflow for the selected UCI datasets, together with a reusable symbolic DNF learner, `BaselineFormulaLearner`.

## Project components

- **Original UCI workflow:** dataset sampling, supplementary classifiers, OCF construction/testing, and comparison plots.
- **Symbolic Baseline learner:** `ocf-vs-baseline/runs/baseline.py`. This learns a disjunction of safe conjunctions from binary-labelled feature vectors.
- **Shared utilities:** data handling, distances, scaling, metrics, and plotting code used by the original workflow.

The DNF learner is retained as a standalone model implementation. It is not yet integrated into the 58-dataset experiment pipeline.

## Setup

Use Python 3.9 or newer and install the dependencies:

```bash
cd ocf-vs-baseline
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set `KRML_DATASETS` to the directory containing the processed UCI dataset files expected by `to_file.py`. For example, when the processed data are in this repository's `datasets` directory:

```bash
export PYTHONPATH="$PWD"
export KRML_DATASETS="$PWD/datasets"
```

## Run the original UCI experiments

From `ocf-vs-baseline`:

```bash
python runs/createsamplings.py
python runs/runexistingmodels.py
python runs/createOCFsfortrainingsets.py
python runs/runtests.py
python runs/construct_plots.py
```

Or run the same stages through the orchestrator:

```bash
python runs/run_all_experiments.py
```

The orchestrator stops if a stage fails. It supports `--skip-sampling`, `--skip-existing-models`, `--skip-ocf`, `--skip-plots`, and `--all-plots`.

The supplementary classifiers are Logistic Regression, SVM, Decision Tree, Random Forest, Gradient Boosting, Neural Network, KNN, Naive Bayes, and the Majority Classifier. The workflow expects the processed UCI datasets to be available; it does not download them.

## Symbolic DNF Baseline learner

Import `BaselineFormulaLearner` from `runs.baseline`. Its `fit(X, y)` method learns a disjunction of conjunctions, `predict(X)` returns binary predictions, and `score(X)` counts the learned terms satisfied by each row.

The learner aggregates repeated feature vectors, excludes candidate terms that match negative examples, and greedily selects safe terms to cover positive examples. Candidate generation is exponential in the number of features, so high-dimensional datasets may be expensive. The learner is currently separate from the UCI experiment scripts; its results are not automatically included in the original workflow.

## Repository layout

- `ocf-vs-baseline/runs/`: original experiment scripts and the DNF learner.
- `ocf-vs-baseline/custom_models/`: supplementary classifier implementations.
- `ocf-vs-baseline/constants.py`, `dataop.py`, `to_file.py`, and related modules: shared experiment utilities.
- `ocf-vs-baseline/requirements.txt`: Python dependencies.
- `BaselineML.pdf`: retained project reference document.

## Source

The original supplementary workflow is based on the `python-code` material from [IteratedBeliefChangeML](https://github.com/nicolas-schwind/IteratedBeliefChangeML).
