"""Task 3: predict first-follow-up CDR worsening from baseline features."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from dementia_data import load_dementia_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _task3_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Create baseline features and a visit-2 worsening target."""
    baseline = data[data["visit"].astype("int64") == 1].set_index("ID")
    first_follow_up = data[data["visit"].astype("int64") == 2].set_index("ID")
    paired_ids = baseline.index.intersection(first_follow_up.index)
    if paired_ids.empty:
        raise ValueError("No patients have both baseline and first follow-up CDR ratings.")

    baseline_cdr = baseline.loc[paired_ids, "CDR"].cat.codes
    follow_up_cdr = first_follow_up.loc[paired_ids, "CDR"].cat.codes
    valid = (baseline_cdr >= 0) & (follow_up_cdr >= 0)
    feature_columns = [
        "age",
        "YOE",
        "SES",
        "MMSE",
        "CDR",
        "eTIV",
        "nWBV",
        "ASF",
        "sex",
        "hand",
    ]
    features = baseline.loc[paired_ids, feature_columns].loc[valid]
    target = (follow_up_cdr.loc[valid] > baseline_cdr.loc[valid]).astype(int)
    if target.nunique() < 2:
        raise ValueError("The worsening target must contain both classes.")
    return features, target.rename("worsened")


def _task3_preprocessor() -> ColumnTransformer:
    numeric_features = ["age", "YOE", "MMSE", "eTIV", "nWBV", "ASF"]
    categorical_features = ["SES", "CDR", "sex", "hand"]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def _task3_model_candidates() -> dict[str, tuple[Pipeline, dict]]:
    return {
        "logistic regression": (
            Pipeline(
                [
                    ("preprocessor", _task3_preprocessor()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "random forest": (
            Pipeline(
                [
                    ("preprocessor", _task3_preprocessor()),
                    (
                        "model",
                        RandomForestClassifier(
                            class_weight="balanced",
                            n_estimators=300,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "model__max_depth": [None, 4, 8],
                "model__min_samples_leaf": [1, 3],
            },
        ),
        "support vector machine": (
            Pipeline(
                [
                    ("preprocessor", _task3_preprocessor()),
                    (
                        "model",
                        SVC(
                            class_weight="balanced",
                            probability=True,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            {"model__C": [0.1, 1.0, 10.0], "model__kernel": ["linear", "rbf"]},
        ),
    }


def _evaluate_task3_model(
    estimator: Pipeline | StackingClassifier,
    parameter_grid: dict,
    features: pd.DataFrame,
    target: pd.Series,
    folds: StratifiedKFold,
) -> tuple[list[float], np.ndarray, np.ndarray]:
    fold_scores = []
    pooled_actual = []
    pooled_probability = []
    for train_index, test_index in folds.split(features, target):
        search = GridSearchCV(
            estimator,
            parameter_grid,
            scoring="average_precision",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            refit=True,
            n_jobs=-1,
        )
        search.fit(features.iloc[train_index], target.iloc[train_index])
        probability = search.predict_proba(features.iloc[test_index])[:, 1]
        fold_scores.append(
            average_precision_score(target.iloc[test_index], probability)
        )
        pooled_actual.extend(target.iloc[test_index])
        pooled_probability.extend(probability)
    return fold_scores, np.asarray(pooled_actual), np.asarray(pooled_probability)


def run_task3_machine_learning(
    data: pd.DataFrame,
    output_dir: str | Path = ".",
) -> str:
    """Train, compare, and plot leakage-safe models for first-follow-up worsening."""
    output_path = Path(output_dir)
    features, target = _task3_dataset(data)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = _task3_model_candidates()
    results = {}

    for name, (estimator, parameter_grid) in candidates.items():
        scores, actual, probability = _evaluate_task3_model(
            estimator, parameter_grid, features, target, folds
        )
        results[name] = {
            "scores": scores,
            "actual": actual,
            "probability": probability,
        }

    best_name = max(results, key=lambda name: np.mean(results[name]["scores"]))
    best_estimator, best_grid = candidates[best_name]
    best_search = GridSearchCV(
        best_estimator,
        best_grid,
        scoring="average_precision",
        cv=folds,
        refit=True,
        n_jobs=-1,
    )
    best_search.fit(features, target)

    precision, recall, _ = precision_recall_curve(
        results[best_name]["actual"], results[best_name]["probability"]
    )
    fig, axis = plt.subplots(figsize=(7, 5))
    for fold_number, (train_index, test_index) in enumerate(
        folds.split(features, target), start=1
    ):
        fold_search = GridSearchCV(
            best_estimator,
            best_grid,
            scoring="average_precision",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            n_jobs=-1,
        )
        fold_search.fit(features.iloc[train_index], target.iloc[train_index])
        fold_probability = fold_search.predict_proba(features.iloc[test_index])[:, 1]
        fold_precision, fold_recall, _ = precision_recall_curve(
            target.iloc[test_index], fold_probability
        )
        axis.plot(
            fold_recall,
            fold_precision,
            alpha=0.35,
            label=f"Fold {fold_number}",
        )
    axis.plot(
        recall,
        precision,
        color="#b2182b",
        linewidth=2,
        label=f"Pooled test folds (AP={np.mean(results[best_name]['scores']):.2f})",
    )
    axis.set(
        title=f"Precision-recall curve: {best_name}",
        xlabel="Recall",
        ylabel="Precision",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path / "task3_precision_recall.png", dpi=150)
    plt.close(fig)

    permutation = permutation_importance(
        best_search,
        features,
        target,
        scoring="average_precision",
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
    )
    importance_order = np.argsort(permutation.importances_mean)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.barh(
        features.columns[importance_order],
        permutation.importances_mean[importance_order],
        xerr=permutation.importances_std[importance_order],
        color="#2166ac",
    )
    axis.set(
        title=f"Positive-class output impact: {best_name}",
        xlabel="Decrease in average precision after permutation",
        ylabel="Baseline feature",
    )
    fig.tight_layout()
    fig.savefig(output_path / "task3_feature_impact.png", dpi=150)
    plt.close(fig)

    train_sizes, train_scores, validation_scores = learning_curve(
        best_search.best_estimator_,
        features,
        target,
        cv=folds,
        scoring="average_precision",
        train_sizes=np.linspace(0.3, 1.0, 5),
        n_jobs=-1,
    )
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        train_sizes,
        train_scores.mean(axis=1),
        marker="o",
        label="Training",
    )
    axis.fill_between(
        train_sizes,
        train_scores.mean(axis=1) - train_scores.std(axis=1),
        train_scores.mean(axis=1) + train_scores.std(axis=1),
        alpha=0.15,
    )
    axis.plot(
        train_sizes,
        validation_scores.mean(axis=1),
        marker="o",
        label="Validation",
    )
    axis.fill_between(
        train_sizes,
        validation_scores.mean(axis=1) - validation_scores.std(axis=1),
        validation_scores.mean(axis=1) + validation_scores.std(axis=1),
        alpha=0.15,
    )
    axis.set(
        title=f"Learning curve: {best_name}",
        xlabel="Training examples",
        ylabel="Average precision",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path / "task3_learning_curve.png", dpi=150)
    plt.close(fig)

    threshold = 0.5
    predicted = (results[best_name]["probability"] >= threshold).astype(int)
    errors = confusion_matrix(results[best_name]["actual"], predicted)
    fig, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        errors,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No worsening", "Worsening"],
        yticklabels=["No worsening", "Worsening"],
        ax=axis,
    )
    axis.set(
        title=f"Pooled test-fold error matrix: {best_name}",
        xlabel="Predicted class",
        ylabel="Observed class",
    )
    fig.tight_layout()
    fig.savefig(output_path / "task3_error_matrix.png", dpi=150)
    plt.close(fig)

    stack_estimators = [
        (
            "logistic",
            candidates["logistic regression"][0],
        ),
        (
            "forest",
            candidates["random forest"][0],
        ),
        (
            "svm",
            candidates["support vector machine"][0],
        ),
    ]
    stack = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42
        ),
        stack_method="predict_proba",
        cv=3,
        n_jobs=-1,
    )
    stack_scores, _, _ = _evaluate_task3_model(
        stack, {}, features, target, folds
    )
    comparison = {
        name: np.mean(result["scores"]) for name, result in results.items()
    }
    comparison["stacked ensemble"] = np.mean(stack_scores)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(comparison.keys(), comparison.values(), color="#67a9cf")
    axis.set(
        title="Model comparison on held-out folds",
        ylabel="Mean average precision",
    )
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path / "task3_model_comparison.png", dpi=150)
    plt.close(fig)

    print(f"Task 3 paired records: {len(features)}; worsening cases: {target.sum()}")
    print(f"Best single model: {best_name}")
    print(f"Best hyperparameters: {best_search.best_params_}")
    print(f"Mean test-fold AP: {comparison[best_name]:.3f}")
    print(f"Stacked ensemble mean test-fold AP: {comparison['stacked ensemble']:.3f}")
    return best_name


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    data = load_dementia_data(PROJECT_ROOT / "data" / "visits")
    run_task3_machine_learning(data, results_dir)


if __name__ == "__main__":
    main()
