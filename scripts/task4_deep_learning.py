#!/usr/bin/env python3
"""Predict CATH superfamilies from domain sequences.

The default run prepares the top-five S60 dataset, tunes and evaluates a
sequence model using class-balanced log-loss, and compares it with S40.
Use --prepare-only to create the requested CSV without importing TensorFlow.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYBXZJUO"
TOKEN_TO_ID = {amino_acid: index + 2 for index, amino_acid in enumerate(AMINO_ACIDS)}
VOCAB_SIZE = len(TOKEN_TO_ID) + 2
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "domain_classification.txt",
    "superfamily_names.txt",
    "seqs_S60.fa",
    "seqs_nonredundant_S40.fa",
)


def _extract_archive(archive_path: Path, destination: Path) -> None:
    """Extract regular files from the supplied archive without allowing path escapes."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:xz") as archive:
        for member in archive.getmembers():
            relative_path = PurePosixPath(member.name)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Unsafe path in archive: {member.name}")
            target = destination.joinpath(*relative_path.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Unsafe path in archive: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise OSError(f"Could not read archive member: {member.name}")
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise ValueError(f"Unsupported archive entry: {member.name}")


def _resolve_data_dir(data_dir: Path, project_root: Path) -> Path:
    if all((data_dir / filename).is_file() for filename in REQUIRED_FILES):
        return data_dir

    archive_path = project_root / "data" / "cath.tar.xz"
    if not archive_path.is_file():
        missing = [name for name in REQUIRED_FILES if not (data_dir / name).is_file()]
        raise FileNotFoundError(
            f"Missing dataset files in {data_dir}: {', '.join(missing)}. "
            "Place cath.tar.xz in data/ or pass --data-dir."
        )

    _extract_archive(archive_path, project_root / "data")
    extracted_dir = project_root / "data" / "proteins"
    missing = [name for name in REQUIRED_FILES if not (extracted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Archive extraction did not provide the required files: {', '.join(missing)}"
        )
    return extracted_dir


def _read_classifications(path: Path) -> dict[str, str]:
    domain_to_superfamily = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            columns = line.split()
            if len(columns) < 5:
                continue
            domain_to_superfamily[columns[0]] = ".".join(columns[1:5])
    return domain_to_superfamily


def _read_identity_groups(path: Path) -> dict[str, str]:
    """Map each domain to its CATH S35 sequence-family group."""
    domain_to_group = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            columns = line.split()
            if len(columns) < 6:
                continue
            superfamily = ".".join(columns[1:5])
            domain_to_group[columns[0]] = f"{superfamily}.S35.{columns[5]}"
    return domain_to_group


def _read_superfamily_names(path: Path) -> dict[str, str]:
    names = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            columns = line.rstrip("\r\n").split("\t", 3)
            if len(columns) >= 1:
                name = columns[3].strip() if len(columns) == 4 else ""
                names[columns[0]] = name
    return names


def _fasta_records(path: Path):
    header = None
    sequence_parts = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence_parts).upper()
                header = line[1:]
                sequence_parts = []
            else:
                sequence_parts.append(line)
    if header is not None:
        yield header, "".join(sequence_parts).upper()


def _domain_id(header: str) -> str:
    parts = header.split("|")
    if len(parts) < 3:
        raise ValueError(f"Unexpected FASTA header: >{header}")
    return parts[2].split("/", 1)[0]


def _load_sequences(path: Path, domain_to_superfamily: dict[str, str]):
    records = []
    for header, sequence in _fasta_records(path):
        superfamily = domain_to_superfamily.get(_domain_id(header))
        if superfamily:
            records.append((sequence, superfamily))
    return records


def _load_sequences_with_groups(
    path: Path,
    domain_to_superfamily: dict[str, str],
    domain_to_group: dict[str, str],
):
    records = []
    for header, sequence in _fasta_records(path):
        domain_id = _domain_id(header)
        superfamily = domain_to_superfamily.get(domain_id)
        group = domain_to_group.get(domain_id)
        if superfamily:
            if not group:
                raise ValueError(
                    f"Missing CATH S35 sequence-family group for domain {domain_id}"
                )
            records.append((sequence, superfamily, group))
    return records


def _group_holdout_indices(labels, groups, n_splits: int, random_state: int):
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.asarray(labels)
    groups = np.asarray(groups)
    group_counts = {
        label: len(set(groups[labels == label]))
        for label in np.unique(labels)
    }
    if not group_counts or min(group_counts.values()) < n_splits:
        raise ValueError(
            "Not enough distinct S35 sequence-family groups in each class for "
            f"a {n_splits}-way grouped split: {group_counts}"
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    return next(splitter.split(np.zeros(len(labels)), labels, groups))


def _display_name(superfamily: str, names: dict[str, str]) -> str:
    description = names.get(superfamily, "").strip()
    return f"{superfamily} - {description}" if description else superfamily


def _select_top_superfamilies(records, names):
    counts = Counter(superfamily for _, superfamily in records)
    eligible = [(label, count) for label, count in counts.items() if count < 1000]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = eligible[:5]
    if len(selected) != 5:
        raise ValueError(
            f"Only {len(selected)} S60 superfamilies have fewer than 1,000 members; "
            "five are required."
        )
    return {
        label: _display_name(label, names)
        for label, _ in selected
    }, selected


def _write_dataset(path: Path, records, selected_names: dict[str, str]) -> None:
    selected = set(selected_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(("sequence", "superfamily"))
        for sequence, superfamily in records:
            if superfamily in selected:
                writer.writerow((sequence, selected_names[superfamily]))


def _encode_sequences(records, labels, max_length: int):
    x = np.zeros((len(records), max_length), dtype=np.int32)
    y = np.asarray(labels)
    truncated = 0
    for index, sequence in enumerate(records):
        if len(sequence) > max_length:
            truncated += 1
        encoded = [TOKEN_TO_ID.get(residue, 1) for residue in sequence[:max_length]]
        x[index, :len(encoded)] = encoded
    return x, y, truncated


def _balanced_sample_weights(labels):
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    class_weights = {
        label: len(labels) / (len(classes) * count)
        for label, count in zip(classes, counts)
    }
    return np.asarray([class_weights[label] for label in labels], dtype=float)


def _negative_macro_log_loss(estimator, x, labels):
    from sklearn.metrics import log_loss

    return -log_loss(
        labels,
        estimator.predict_proba(x),
        labels=estimator.classes_,
        sample_weight=_balanced_sample_weights(labels),
    )


def _write_history_plot(history, output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    epochs = range(1, len(history.history["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history.history["accuracy"], label="Training")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[0].set(
        title="Accuracy (secondary)",
        xlabel="Epoch",
        ylabel="Accuracy",
    )
    axes[1].plot(epochs, history.history["loss"], label="Training")
    axes[1].plot(epochs, history.history["val_loss"], label="Validation")
    axes[1].set(
        title="Class-balanced log-loss",
        xlabel="Epoch",
        ylabel="Log-loss",
    )
    for axis in axes:
        axis.legend()
        axis.grid(True, alpha=0.25)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _make_estimator_class():
    try:
        import tensorflow as tf
        from sklearn.base import BaseEstimator, ClassifierMixin
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
    except ImportError as error:
        raise RuntimeError(
            "Training requires TensorFlow and scikit-learn. Install them on the "
            "deep-learning VM, or run with --prepare-only to create the dataset."
        ) from error

    gpu_devices = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__}; visible GPUs: {len(gpu_devices)}")
    if not gpu_devices:
        print(
            "TensorFlow will train on CPU. For GPU training, install a "
            "TensorFlow/CUDA/cuDNN combination supported by this server."
        )

    class SequenceClassifier(ClassifierMixin, BaseEstimator):
        def __init__(
            self,
            layer_type="dense",
            units=64,
            learning_rate=0.0015,
            dropout_rate=0.5,
            l2_strength=0.0001,
            epochs=50,
            batch_size=32,
            random_state=42,
        ):
            self.layer_type = layer_type
            self.units = units
            self.learning_rate = learning_rate
            self.dropout_rate = dropout_rate
            self.l2_strength = l2_strength
            self.epochs = epochs
            self.batch_size = batch_size
            self.random_state = random_state

        def _build_model(self, sequence_length, class_count):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(self.random_state)
            inputs = tf.keras.Input(shape=(sequence_length,), dtype="int32")
            if self.layer_type == "dense":
                embedded = tf.keras.layers.Embedding(
                    input_dim=VOCAB_SIZE, output_dim=16, mask_zero=True
                )(inputs)
                features = tf.keras.layers.GlobalAveragePooling1D()(embedded)
                features = tf.keras.layers.Dense(
                    self.units,
                    activation="relu",
                    kernel_regularizer=tf.keras.regularizers.l2(self.l2_strength),
                )(features)
            elif self.layer_type == "cnn":
                mask = tf.keras.layers.Lambda(
                    lambda tokens: tf.cast(
                        tf.expand_dims(tf.not_equal(tokens, 0), axis=-1),
                        tf.float32,
                    )
                )(inputs)
                embedded = tf.keras.layers.Embedding(
                    input_dim=VOCAB_SIZE, output_dim=16, mask_zero=False
                )(inputs)
                embedded = tf.keras.layers.Multiply()([embedded, mask])
                features = tf.keras.layers.Conv1D(
                    filters=self.units,
                    kernel_size=5,
                    padding="same",
                    activation="relu",
                    kernel_regularizer=tf.keras.regularizers.l2(self.l2_strength),
                )(embedded)
                features = tf.keras.layers.Multiply()([features, mask])
                features = tf.keras.layers.GlobalMaxPooling1D()(features)
            else:
                raise ValueError(f"Unsupported layer type: {self.layer_type}")
            features = tf.keras.layers.Dropout(self.dropout_rate)(features)
            outputs = tf.keras.layers.Dense(class_count, activation="softmax")(features)
            model = tf.keras.Model(inputs=inputs, outputs=outputs)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            return model

        def fit(self, x, y, validation_data=None, fit_groups=None):
            self.label_encoder_ = LabelEncoder().fit(y)
            encoded_y = self.label_encoder_.transform(y)
            self.classes_ = self.label_encoder_.classes_
            self.model_ = self._build_model(x.shape[1], len(self.classes_))
            fit_x = x
            fit_y = encoded_y
            if validation_data is None:
                if fit_groups is not None:
                    train_indices, validation_indices = _group_holdout_indices(
                        encoded_y,
                        fit_groups,
                        n_splits=5,
                        random_state=self.random_state,
                    )
                    fit_x, validation_x = x[train_indices], x[validation_indices]
                    fit_y = encoded_y[train_indices]
                    validation_y = encoded_y[validation_indices]
                else:
                    fit_x, validation_x, fit_y, validation_y = train_test_split(
                        x,
                        encoded_y,
                        test_size=0.1,
                        random_state=self.random_state,
                        stratify=encoded_y,
                    )
            else:
                validation_x, validation_y = validation_data
                validation_y = self.label_encoder_.transform(validation_y)
            validation_weights = _balanced_sample_weights(validation_y)
            unique_labels, label_counts = np.unique(fit_y, return_counts=True)
            class_weights = {
                int(label): len(fit_y) / (len(unique_labels) * count)
                for label, count in zip(unique_labels, label_counts)
            }
            fit_options = {
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "verbose": 0,
                "validation_data": (
                    validation_x,
                    validation_y,
                    validation_weights,
                ),
                "class_weight": class_weights,
                "callbacks": [
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        mode="min",
                        min_delta=0.01,
                        patience=5,
                        restore_best_weights=True,
                    )
                ],
            }
            self.history_ = self.model_.fit(fit_x, fit_y, **fit_options)
            return self

        def predict_proba(self, x):
            return self.model_.predict(x, batch_size=self.batch_size, verbose=0)

        def predict(self, x):
            encoded_predictions = np.argmax(self.predict_proba(x), axis=1)
            return self.label_encoder_.inverse_transform(encoded_predictions)

    return SequenceClassifier


def _train_and_evaluate(args, data_dir: Path, results_dir: Path, records, s60_selection):
    from sklearn.model_selection import (
        GridSearchCV,
        StratifiedGroupKFold,
        cross_validate,
    )

    SequenceClassifier = _make_estimator_class()
    selected_ids = [label for label, _ in s60_selection]
    s60_records = [(seq, label) for seq, label in records if label in selected_ids]
    if any(count < args.cv for _, count in s60_selection):
        raise ValueError(
            "At least one selected superfamily has fewer samples than the "
            "requested number of cross-validation folds."
        )

    sequence_length = args.max_length
    identity_groups = _read_identity_groups(
        data_dir / "domain_classification.txt"
    )
    grouped_s60_records = [
        (sequence, label, group)
        for sequence, label, group in _load_sequences_with_groups(
            data_dir / "seqs_S60.fa",
            _read_classifications(data_dir / "domain_classification.txt"),
            identity_groups,
        )
        if label in selected_ids
    ]
    x60, y60, truncated60 = _encode_sequences(
        [sequence for sequence, _, _ in grouped_s60_records],
        [label for _, label, _ in grouped_s60_records],
        sequence_length,
    )
    groups60 = np.asarray([group for _, _, group in grouped_s60_records])

    train_validation_indices, test_indices = _group_holdout_indices(
        y60,
        groups60,
        n_splits=max(2, round(1 / args.test_fraction)),
        random_state=args.random_state,
    )
    train_validation_x = x60[train_validation_indices]
    train_validation_y = y60[train_validation_indices]
    train_validation_groups = groups60[train_validation_indices]
    train_indices, validation_indices = _group_holdout_indices(
        train_validation_y,
        train_validation_groups,
        n_splits=max(2, round(1 / args.validation_fraction)),
        random_state=args.random_state + 1,
    )
    x_train = train_validation_x[train_indices]
    y_train = train_validation_y[train_indices]
    groups_train = train_validation_groups[train_indices]
    x_validation = train_validation_x[validation_indices]
    y_validation = train_validation_y[validation_indices]
    groups_validation = train_validation_groups[validation_indices]
    x_test = x60[test_indices]
    y_test = y60[test_indices]
    groups_test = groups60[test_indices]
    if (
        set(groups_train) & set(groups_validation)
        or set(groups_train) & set(groups_test)
        or set(groups_validation) & set(groups_test)
    ):
        raise RuntimeError("S35 identity groups overlap between data splits.")

    cv = StratifiedGroupKFold(
        n_splits=args.cv, shuffle=True, random_state=args.random_state
    )
    estimator = SequenceClassifier(
        epochs=args.epochs,
        random_state=args.random_state,
    )
    parameter_grid = [
        {
            "layer_type": ["dense"],
            "units": [64],
            "learning_rate": [0.0015],
            "dropout_rate": [0.5],
            "l2_strength": [0.001],
        },
        {
            "layer_type": ["cnn"],
            "units": [64, 128],
            "learning_rate": [0.0015],
            "dropout_rate": [0.3, 0.5],
            "l2_strength": [0.0001, 0.001],
        },
    ]
    search = GridSearchCV(
        estimator,
        parameter_grid,
        scoring={
            "neg_macro_log_loss": _negative_macro_log_loss,
            "macro_f1": "f1_macro",
            "accuracy": "accuracy",
        },
        cv=cv,
        n_jobs=1,
        return_train_score=True,
        refit="neg_macro_log_loss",
        error_score="raise",
    )
    search.fit(
        x_train,
        y_train,
        groups=groups_train,
        fit_groups=groups_train,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    architecture_rows = []
    for index, params in enumerate(search.cv_results_["params"]):
        architecture_rows.append(
            {
                "layer_type": params["layer_type"],
                "units": params["units"],
                "learning_rate": params["learning_rate"],
                "dropout_rate": params["dropout_rate"],
                "l2_strength": params["l2_strength"],
                "mean_train_macro_log_loss": -search.cv_results_[
                    "mean_train_neg_macro_log_loss"
                ][index],
                "mean_cv_macro_log_loss": -search.cv_results_[
                    "mean_test_neg_macro_log_loss"
                ][index],
                "std_cv_macro_log_loss": search.cv_results_[
                    "std_test_neg_macro_log_loss"
                ][index],
                "mean_train_accuracy": search.cv_results_[
                    "mean_train_accuracy"
                ][index],
                "mean_cv_accuracy": search.cv_results_["mean_test_accuracy"][index],
                "std_cv_accuracy": search.cv_results_["std_test_accuracy"][index],
                "mean_cv_macro_f1": search.cv_results_["mean_test_macro_f1"][index],
                "std_cv_macro_f1": search.cv_results_["std_test_macro_f1"][index],
            }
        )
    architecture_rows.sort(key=lambda row: row["mean_cv_macro_log_loss"])
    architecture_path = results_dir / "architecture_comparison.csv"
    with architecture_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=architecture_rows[0].keys())
        writer.writeheader()
        writer.writerows(architecture_rows)

    best_estimator = SequenceClassifier(
        **search.best_params_,
        epochs=args.epochs,
        random_state=args.random_state,
    )
    best_estimator.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
    )
    test_macro_log_loss = -_negative_macro_log_loss(best_estimator, x_test, y_test)
    test_probabilities = best_estimator.predict_proba(x_test)
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        log_loss,
    )

    test_predictions = best_estimator.predict(x_test)
    test_accuracy = accuracy_score(y_test, test_predictions)
    test_log_loss = log_loss(
        y_test,
        test_probabilities,
        labels=best_estimator.classes_,
    )
    test_macro_f1 = f1_score(
        y_test, test_predictions, average="macro"
    )
    uniform_baseline_macro_log_loss = float(np.log(len(best_estimator.classes_)))
    epochs_ran = len(best_estimator.history_.history["loss"])
    best_epoch = int(np.argmin(best_estimator.history_.history["val_loss"])) + 1
    test_metrics_path = results_dir / "test_metrics.csv"
    with test_metrics_path.open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=(
                "test_samples",
                "test_log_loss",
                "test_macro_log_loss",
                "test_accuracy",
                "test_macro_f1",
                "uniform_baseline_macro_log_loss",
                "best_layer_type",
                "best_units",
                "best_learning_rate",
                "best_dropout_rate",
                "best_l2_strength",
                "epochs_ran",
                "best_epoch",
                "train_samples",
                "early_stopping_validation_samples",
                "test_identity_groups",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "test_samples": len(y_test),
                "test_log_loss": test_log_loss,
                "test_macro_log_loss": test_macro_log_loss,
                "test_accuracy": test_accuracy,
                "test_macro_f1": test_macro_f1,
                "uniform_baseline_macro_log_loss": uniform_baseline_macro_log_loss,
                "best_layer_type": search.best_params_["layer_type"],
                "best_units": search.best_params_["units"],
                "best_learning_rate": search.best_params_["learning_rate"],
                "best_dropout_rate": search.best_params_["dropout_rate"],
                "best_l2_strength": search.best_params_["l2_strength"],
                "epochs_ran": epochs_ran,
                "best_epoch": best_epoch,
                "train_samples": len(y_train),
                "early_stopping_validation_samples": len(y_validation),
                "test_identity_groups": len(set(groups_test)),
            }
        )
    class_report_path = results_dir / "test_classification_report.csv"
    class_report = classification_report(
        y_test,
        test_predictions,
        output_dict=True,
        zero_division=0,
    )
    with class_report_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=("class", "precision", "recall", "f1-score", "support"),
        )
        writer.writeheader()
        for class_name, metrics in class_report.items():
            if isinstance(metrics, dict):
                writer.writerow({"class": class_name, **metrics})
    test_labels = best_estimator.classes_
    matrix_path = results_dir / "test_confusion_matrix.csv"
    matrix = confusion_matrix(y_test, test_predictions, labels=test_labels)
    with matrix_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["actual/predicted", *test_labels])
        for label, row in zip(test_labels, matrix):
            writer.writerow([label, *row])
    _write_history_plot(
        best_estimator.history_,
        results_dir / "training_history_s60.png",
        "S60: training and validation performance",
    )

    evaluation_rows = []
    s40_group_records = [
        (sequence, label, group)
        for sequence, label, group in _load_sequences_with_groups(
            data_dir / "seqs_nonredundant_S40.fa",
            _read_classifications(data_dir / "domain_classification.txt"),
            identity_groups,
        )
        if label in selected_ids
    ]
    for subset_name, subset_records in (
        ("S60", grouped_s60_records),
        ("S40", s40_group_records),
    ):
        if not subset_records:
            evaluation_rows.append(
                {
                    "subset": subset_name,
                    "samples": 0,
                    "identity_groups": 0,
                    "cross_validation_macro_log_loss_mean": "",
                    "cross_validation_macro_log_loss_std": "",
                    "cross_validation_accuracy_mean": "",
                    "cross_validation_accuracy_std": "",
                    "cross_validation_macro_f1_mean": "",
                    "cross_validation_macro_f1_std": "",
                    "status": "No sequences for selected superfamilies",
                }
            )
            continue
        subset_labels = [label for _, label, _ in subset_records]
        subset_groups = np.asarray([group for _, _, group in subset_records])
        subset_group_counts = {
            label: len(
                set(
                    subset_groups[
                        np.asarray(subset_labels) == label
                    ]
                )
            )
            for label in set(subset_labels)
        }
        if len(subset_group_counts) != 5 or min(subset_group_counts.values()) < args.cv:
            evaluation_rows.append(
                {
                    "subset": subset_name,
                    "samples": len(subset_records),
                    "identity_groups": len(set(subset_groups)),
                    "cross_validation_macro_log_loss_mean": "",
                    "cross_validation_macro_log_loss_std": "",
                    "cross_validation_accuracy_mean": "",
                    "cross_validation_accuracy_std": "",
                    "cross_validation_macro_f1_mean": "",
                    "cross_validation_macro_f1_std": "",
                    "status": (
                        f"Grouped CV requires at least {args.cv} distinct S35 "
                        "groups in each selected superfamily"
                    ),
                }
            )
            continue
        subset_x, subset_y, _ = _encode_sequences(
            [sequence for sequence, _, _ in subset_records],
            subset_labels,
            sequence_length,
        )
        scores = cross_validate(
            SequenceClassifier(
                **search.best_params_,
                epochs=args.epochs,
                random_state=args.random_state,
            ),
            subset_x,
            subset_y,
            groups=subset_groups,
            params={"fit_groups": subset_groups},
            cv=StratifiedGroupKFold(
                n_splits=args.cv, shuffle=True, random_state=args.random_state
            ),
            scoring={
                "neg_macro_log_loss": _negative_macro_log_loss,
                "macro_f1": "f1_macro",
                "accuracy": "accuracy",
            },
            n_jobs=1,
            error_score="raise",
        )
        evaluation_rows.append(
            {
                "subset": subset_name,
                "samples": len(subset_records),
                "identity_groups": len(set(subset_groups)),
                "cross_validation_macro_log_loss_mean": float(
                    -np.mean(scores["test_neg_macro_log_loss"])
                ),
                "cross_validation_macro_log_loss_std": float(
                    np.std(scores["test_neg_macro_log_loss"])
                ),
                "cross_validation_accuracy_mean": float(
                    np.mean(scores["test_accuracy"])
                ),
                "cross_validation_accuracy_std": float(
                    np.std(scores["test_accuracy"])
                ),
                "cross_validation_macro_f1_mean": float(
                    np.mean(scores["test_macro_f1"])
                ),
                "cross_validation_macro_f1_std": float(
                    np.std(scores["test_macro_f1"])
                ),
                "status": "Grouped by S35; S60-selected hyperparameters",
            }
        )

    comparison_path = results_dir / "s60_vs_s40.csv"
    with comparison_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=evaluation_rows[0].keys())
        writer.writeheader()
        writer.writerows(evaluation_rows)

    print("\nGrid-search architecture comparison (selected by macro log-loss):")
    for row in architecture_rows:
        print(
            f"  {row['layer_type']:>5} | units={row['units']:>3} | "
            f"lr={row['learning_rate']:<7} | "
            f"dropout={row['dropout_rate']:.1f} | "
            f"train macro log-loss={row['mean_train_macro_log_loss']:.3f} | "
            f"CV macro log-loss={row['mean_cv_macro_log_loss']:.3f} | "
            f"CV macro-F1={row['mean_cv_macro_f1']:.3f} "
            f"+/- {row['std_cv_macro_f1']:.3f} | "
            f"CV accuracy (secondary)={row['mean_cv_accuracy']:.3f}"
        )
    print(f"\nBest parameters: {search.best_params_}")
    print(f"Early stopping: ran {epochs_ran} epochs; best epoch was {best_epoch}")
    print(
        f"Untouched test macro log-loss: {test_macro_log_loss:.3f}; "
        f"unweighted log-loss: {test_log_loss:.3f}; "
        f"macro-F1: {test_macro_f1:.3f}; "
        f"accuracy (secondary): {test_accuracy:.3f}; "
        f"uniform baseline macro log-loss: "
        f"{uniform_baseline_macro_log_loss:.3f}"
    )
    print(
        f"Grouped split sizes: train={len(y_train)}, "
        f"early-stop validation={len(y_validation)}, test={len(y_test)}"
    )
    print(
        f"Truncated sequences at {sequence_length} residues: "
        f"{truncated60}/{len(s60_records)}"
    )
    print(f"S60/S40 comparison: {comparison_path}")
    print(f"Untouched test metrics: {test_metrics_path}")
    print(f"Per-class test metrics: {class_report_path}")
    print(f"Test confusion matrix: {matrix_path}")
    print(
        "Interpret the S60/S40 comparison cautiously: the same S60-selected "
        "hyperparameters are used; sample counts differ. Folds are grouped by "
        "CATH S35 sequence family to reduce close-homologue leakage."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "proteins",
        help="Directory containing the extracted CATH protein files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory for plots, metrics, and evaluation tables.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "processed",
        help="Directory for generated datasets.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length; longer sequences are truncated.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv", type=int, default=3, help="Stratified CV folds.")
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Approximate fraction of identity groups reserved for final testing.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write the requested S60 CSV without training or importing TensorFlow.",
    )
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.cv < 2:
        parser.error("--cv must be at least 2")
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")

    data_dir = _resolve_data_dir(args.data_dir, PROJECT_ROOT)
    domain_to_superfamily = _read_classifications(
        data_dir / "domain_classification.txt"
    )
    names = _read_superfamily_names(data_dir / "superfamily_names.txt")
    s60_records = _load_sequences(data_dir / "seqs_S60.fa", domain_to_superfamily)
    display_names, selection = _select_top_superfamilies(s60_records, names)

    dataset_path = args.processed_dir / "cath_s60_top5.csv"
    _write_dataset(dataset_path, s60_records, display_names)
    print("Selected S60 superfamilies (members in S60):")
    for superfamily, count in selection:
        print(f"  {display_names[superfamily]}: {count}")
    print(f"Dataset written to {dataset_path}")

    if not args.prepare_only:
        _train_and_evaluate(
            args, data_dir, args.output_dir, s60_records, selection
        )


if __name__ == "__main__":
    main()
