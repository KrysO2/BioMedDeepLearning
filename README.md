# BiomedDataAI project

Run task scripts from this project directory. Each script resolves inputs and
outputs relative to the project root, regardless of the shell's working
directory.

```text
project/
  data/       raw input datasets
  processed/  generated, reusable datasets
  results/    generated figures, tables, and metrics
  scripts/    one entry-point script per task and shared helpers
```

## Data

- `data/sequences.txt`: local input protein sequences for Task 1; excluded
  from Git.
- `data/visits/`: source visit CSVs for Tasks 2 and 3. These files are local
  inputs and are excluded from Git, as are their generated participant-level
  outputs.
- `data/cath.tar.xz` and `data/proteins/`: Task 4 CATH source archive and
  extracted source files.

## Run individual tasks

Install dependencies into the project's virtual environment, then invoke from
the project root:

```bash
python scripts/task1_homology.py
python scripts/task2_dementia_analysis.py
python scripts/task3_dementia_prediction.py
```

Task 4 data preparation can be run without TensorFlow or model training:

```bash
python scripts/task4_deep_learning.py --prepare-only
```

For Task 4 model training, use the deep-learning VM:

```bash
python scripts/task4_deep_learning.py
```

The Task 4 default performs grouped cross-validation, early stopping, and a
separate untouched test evaluation. Do not treat the test set as a tuning set.

## Outputs

- Task 1 writes `results/homology_network.png`.
- Task 2 writes dementia analysis figures, a chi-square table, and
  `processed/dementia_visits_clean.csv` locally; Git ignores these outputs
  because they are derived from participant visit data.
- Task 3 writes model-comparison, precision-recall, learning-curve,
  permutation-importance, and confusion-matrix figures locally; Git ignores
  these participant-derived outputs.
- Task 4 writes `processed/cath_s60_top5.csv` and its model metrics/figures to
  `results/`.

The historical `import lzma.py` was split into the Task 1, Task 2, and Task 3
entry points. `scripts/dementia_data.py` contains shared data cleaning used by
Tasks 2 and 3.
