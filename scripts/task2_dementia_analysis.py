"""Task 2: longitudinal CDR, attribute association, and regression plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from dementia_data import NUMERIC_ATTRIBUTES, _follow_up_records, load_dementia_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def plot_disease_progression(
    data: pd.DataFrame,
    output_path: str | Path = "disease_progression.png",
) -> None:
    """Plot individual and aggregate CDR progression across follow-up visits."""
    follow_up = _follow_up_records(data)
    if follow_up.empty:
        raise ValueError("No follow-up records with a dementia rating were found.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    sns.lineplot(
        data=follow_up,
        x="visit",
        y="cdr_score",
        units="ID",
        estimator=None,
        color="#9aa0a6",
        alpha=0.25,
        marker="o",
        ax=axes[0],
    )
    sns.lineplot(
        data=follow_up,
        x="visit",
        y="cdr_score",
        estimator="mean",
        errorbar=("ci", 95),
        seed=42,
        marker="o",
        color="#b2182b",
        linewidth=2,
        ax=axes[0],
    )
    axes[0].set(
        title="Follow-up dementia progression",
        xlabel="Visit",
        ylabel="CDR (ordinal score)",
        yticks=range(4),
        yticklabels=["none", "very mild", "mild", "moderate"],
    )

    proportions = (
        follow_up.groupby(["visit", "CDR"], observed=False)
        .size()
        .groupby(level=0)
        .transform(lambda values: values / values.sum())
        .rename("proportion")
        .reset_index()
    )
    sns.barplot(
        data=proportions,
        x="visit",
        y="proportion",
        hue="CDR",
        hue_order=["none", "very mild", "mild", "moderate"],
        palette="Reds",
        ax=axes[1],
    )
    axes[1].set(
        title="Follow-up CDR distribution",
        xlabel="Visit",
        ylabel="Proportion of records",
    )
    axes[1].legend(title="CDR", loc="upper right")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_attribute_interactions(
    data: pd.DataFrame,
    screening_output_path: str | Path = "attribute_chi_square_screening.png",
    p_value_output_path: str | Path = "attribute_chi_square_p_values.png",
) -> list[dict]:
    """Screen visit-2 attributes against CDR and plot all chi-square p-values."""
    follow_up = data.loc[
        (data["visit"].astype("int64") == 2) & data["CDR"].notna()
    ].copy()
    cdr_order = ["none", "very mild", "mild", "moderate"]
    candidate_attributes = [
        column
        for column in NUMERIC_ATTRIBUTES + ("sex", "hand", "SES")
        if column in follow_up.columns
    ]
    prepared = {}
    results = []
    not_testable = []

    for attribute in candidate_attributes:
        values = follow_up[attribute]
        if attribute in NUMERIC_ATTRIBUTES:
            values = pd.to_numeric(values, errors="coerce")
            binned = pd.qcut(values, q=3, duplicates="drop")
            if binned.nunique() < 2:
                not_testable.append(attribute)
                continue
            labels = [f"T{i + 1}" for i in range(binned.cat.categories.size)]
            feature = pd.Series(
                pd.Categorical(
                    binned.cat.codes.map(
                        {i: labels[i] for i in range(len(labels))}
                    ),
                    categories=labels,
                    ordered=True,
                ),
                index=follow_up.index,
                name=attribute,
            )
        else:
            feature = values.astype("string")

        valid = feature.notna() & follow_up["CDR"].notna()
        observed_feature = feature.loc[valid]
        observed_cdr = follow_up.loc[valid, "CDR"].astype("string")
        table = pd.crosstab(observed_feature, observed_cdr).reindex(
            columns=cdr_order, fill_value=0
        )
        table = table.loc[table.sum(axis=1) > 0]
        table = table.loc[:, table.sum(axis=0) > 0]
        if table.shape[0] < 2 or table.shape[1] < 2:
            not_testable.append(attribute)
            continue

        statistic, p_value, degrees_of_freedom, expected = chi2_contingency(
            table, correction=False
        )
        sample_size = table.to_numpy().sum()
        dimension = min(table.shape) - 1
        cramers_v = np.sqrt(statistic / (sample_size * dimension))
        results.append(
            {
                "attribute": attribute,
                "chi2": statistic,
                "p_value": p_value,
                "degrees_of_freedom": degrees_of_freedom,
                "cramers_v": cramers_v,
                "expected_below_5": int((expected < 5).sum()),
            }
        )
        prepared[attribute] = table

    if not results:
        raise ValueError("No attributes had enough variation for chi-square testing.")

    results.sort(key=lambda result: result["p_value"])
    columns = 3
    rows = int(np.ceil(len(results) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(15, 4.1 * rows), squeeze=False
    )
    for rank, (axis, result) in enumerate(zip(axes.flat, results), start=1):
        table = prepared[result["attribute"]]
        proportions = table.div(table.sum(axis=1), axis=0)
        proportions.plot(
            kind="bar",
            stacked=True,
            color=sns.color_palette("Reds", n_colors=table.shape[1]),
            ax=axis,
        )
        axis.set_title(
            f"{rank}. {result['attribute']}: $\\chi^2$="
            f"{result['chi2']:.2f}, p={result['p_value']:.3g}, "
            f"V={result['cramers_v']:.2f}, E<5={result['expected_below_5']}"
        )
        axis.set_xlabel(result["attribute"])
        axis.set_ylabel("Proportion within attribute group")
        axis.tick_params(axis="x", rotation=25)
        axis.legend(title="Follow-up CDR", fontsize="small")

    for axis in axes.flat[len(results):]:
        axis.set_visible(False)
    fig.suptitle(
        "Chi-square screening of visit-2 attributes against CDR (numeric measures in tertiles)",
        fontsize=13,
    )
    if not_testable:
        fig.text(
            0.5,
            0.01,
            f"Not testable (single observed category): {', '.join(not_testable)}",
            ha="center",
        )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(screening_output_path, dpi=150)
    plt.close(fig)

    p_values = np.array(
        [max(result["p_value"], np.finfo(float).tiny) for result in results]
    )
    fig, axis = plt.subplots(figsize=(9, max(5, 0.48 * len(results))))
    axis.barh(
        [result["attribute"] for result in results],
        p_values,
        color="#4393c3",
    )
    axis.set_xscale("log")
    axis.set_xlim(min(p_values) * 0.5, max(1.5, max(p_values) * 1.5))
    axis.axvline(
        0.05, color="#b2182b", linestyle="--", linewidth=1, label="p = 0.05"
    )
    for y_position, result, p_value in zip(range(len(results)), results, p_values):
        axis.text(
            p_value * 1.08,
            y_position,
            f"{result['p_value']:.2e}",
            va="center",
            fontsize=9,
        )
    axis.invert_yaxis()
    axis.set(
        title="First-follow-up attribute chi-square tests ranked by p-value",
        xlabel="Chi-square p-value (log scale)",
        ylabel="Attribute",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(p_value_output_path, dpi=150)
    plt.close(fig)
    return results


def plot_top_attribute_regressions(
    data: pd.DataFrame,
    output_path: str | Path = "top_three_attribute_regressions.png",
) -> list[str]:
    """Plot regression lines for the three numeric attributes most associated with CDR."""
    follow_up = _follow_up_records(data)
    correlations = {}
    for attribute in NUMERIC_ATTRIBUTES:
        values = pd.to_numeric(follow_up[attribute], errors="coerce")
        valid = values.notna() & follow_up["cdr_score"].notna()
        if valid.sum() >= 3 and values[valid].nunique() > 1:
            correlations[attribute] = values[valid].corr(
                follow_up.loc[valid, "cdr_score"], method="spearman"
            )
    top_attributes = sorted(
        correlations, key=lambda attribute: abs(correlations[attribute]), reverse=True
    )[:3]
    if len(top_attributes) < 3:
        raise ValueError("At least three usable numeric attributes are required.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for axis, attribute in zip(axes, top_attributes):
        subset = follow_up[["cdr_score", attribute]].copy()
        subset[attribute] = pd.to_numeric(subset[attribute], errors="coerce")
        subset = subset.dropna()
        sns.regplot(
            data=subset,
            x=attribute,
            y="cdr_score",
            scatter_kws={"alpha": 0.45},
            line_kws={"color": "#b2182b", "linewidth": 2},
            ax=axis,
        )
        axis.set(
            title=f"{attribute} (Spearman {correlations[attribute]:.2f})",
            xlabel=attribute,
            ylabel="CDR (ordinal score)",
            yticks=range(4),
            yticklabels=["none", "very mild", "mild", "moderate"],
        )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return top_attributes


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = PROJECT_ROOT / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    data = load_dementia_data(PROJECT_ROOT / "data" / "visits")
    data.to_csv(processed_dir / "dementia_visits_clean.csv", index=False)
    plot_disease_progression(data, results_dir / "disease_progression.png")
    chi_square_results = plot_attribute_interactions(
        data,
        results_dir / "attribute_chi_square_screening.png",
        results_dir / "attribute_chi_square_p_values.png",
    )
    pd.DataFrame(chi_square_results).to_csv(
        results_dir / "attribute_chi_square_results.csv", index=False
    )
    top_attributes = plot_top_attribute_regressions(
        data, results_dir / "top_three_attribute_regressions.png"
    )
    print(f"Loaded {len(data)} visit records for {data['ID'].nunique()} participants.")
    print("Chi-square ranking:", [row["attribute"] for row in chi_square_results])
    print("Top numeric associations:", top_attributes)


if __name__ == "__main__":
    main()
