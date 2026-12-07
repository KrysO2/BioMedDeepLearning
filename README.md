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
  epoch for the selected model.
- `architecture_comparison.csv`: stratified-CV results for a dense baseline
  and shallow/deep CNNs, including 128/256 units, 0.001/0.0015 learning rates,
  and 0.3/0.5 dropout rates for CNN variants.
- `validation_metrics.csv`: held-out S60 accuracy, macro-F1, loss, and a
  majority-class accuracy baseline, plus the number of epochs run and best
  validation-loss epoch after early stopping.
- `s60_vs_s40.csv`: stratified cross-validation results on both subsets using
  hyperparameters selected on S60.

Grid search selects by accuracy; macro-F1 is also reported. Use both metrics
in the report because class counts are not identical. Early stopping monitors
validation loss, uses a patience of five epochs, and restores the best weights.
Grid-search and cross-validation fits reserve a stratified 10% of each training
fold for early stopping; outer validation/test folds are not used for this.

## Interpreting the comparison

The S40 experiment uses the S60-selected classes and hyperparameters, rather
than tuning separately on S40. Discuss the sample counts alongside scores:
differences can reflect data quantity as well as difficulty. The random
stratified folds do not guarantee that related homologous sequences remain in
one fold, so CV may overestimate performance on genuinely novel families.
Report the selected classes, split/CV settings, truncation count, scores, and
these limitations. A successful CPU run is valid evidence; mention that GPU
acceleration was unavailable if Apporto reports zero visible GPUs.
