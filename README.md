# CATH protein superfamily prediction

This project predicts which of five CATH superfamilies a domain sequence
belongs to. It is a proxy for protein function, not a direct prediction of
experimental function.

## Run

Use Python 3.10 to 3.12. On the Apporto VM, create and activate a virtual
environment, install `requirements.txt`, then run:

```bash
python DeepLearning.py --epochs 2 --cv 2
```

The short command above is a smoke-sized experiment, not final report evidence.
Use the default `--epochs 50 --cv 3` (or justify chosen values) for the final
analysis. The script prints the TensorFlow version and visible GPU count. If no
GPU is visible, it continues on CPU; CUDA/cuDNN warnings mean TensorFlow could
not initialize GPU support and do not by themselves mean CPU training failed.

To create only the required CSV, without importing TensorFlow:

```bash
python DeepLearning.py --prepare-only
```

## Analyses and outputs

The S60 classes are the five most frequent CATH H superfamilies with fewer
than 1,000 S60 sequences. The output CSV has exactly `sequence` and
`superfamily` columns. Sequences longer than `--max-length` (512 by default)
are truncated; the number truncated is reported.

The full run creates these files in `results/`:

- `cath_s60_top5.csv`: prepared sequence/class dataset.
- `training_history_s60.png`: training and validation accuracy and loss by
  epoch for the selected model; the early-stopping validation split is
  separate from the final test set.
- `architecture_comparison.csv`: S35-grouped CV results for a regularized
  dense baseline and smaller shallow CNNs (64/128 filters), at learning rate
  0.0015, comparing 0.3/0.5 dropout and L2 strengths of 0.0001/0.001.
- `test_metrics.csv`: final S60 accuracy, macro-F1, loss, majority-class
  baseline, selected parameters, split sizes, and best epoch. This test split
  is not used for early stopping or model selection.
- `test_classification_report.csv` and `test_confusion_matrix.csv`: per-class
  precision/recall/F1 and test-set confusion counts.
- `s60_vs_s40.csv`: S35-grouped cross-validation results on both subsets using
  hyperparameters selected on S60.

Grid search selects by accuracy; macro-F1 is also reported. Use both metrics
in the report because class counts are not identical. Early stopping monitors
validation loss, uses a patience of five epochs, and restores the best weights.
The workflow reserves approximately 20% of S60 sequence-family groups for an
untouched test set, then holds out approximately 20% of the remaining groups
for early stopping. Grid-search and cross-validation folds, as well as their
internal early-stopping splits, are grouped by the CATH S35 (35% identity)
sequence-family identifier. This reduces leakage from close sequence
relatives across splits. Because group sizes vary, resulting split fractions
can differ slightly from their nominal values. The test set is not used for
early stopping or hyperparameter selection.
The test and early-stopping fractions can be changed with `--test-fraction`
and `--validation-fraction`; grouped folds approximate each requested
fraction. The model search is limited to a dense baseline and smaller
single-layer CNNs with L2 regularization to test whether reduced capacity and
weight penalties narrow the previous training/CV gap.

## Interpreting the comparison

The S40 experiment uses the S60-selected classes and hyperparameters, rather
than tuning separately on S40. Discuss sample counts alongside scores:
differences can reflect data quantity as well as difficulty. S35 grouping
reduces close-family leakage but does not guarantee that every more distant
homologue is independent across folds. Report selected classes, split/CV
settings, truncation count, scores, and these limitations. A successful CPU
run is valid evidence; mention that GPU acceleration was unavailable if
Apporto reports zero visible GPUs.
