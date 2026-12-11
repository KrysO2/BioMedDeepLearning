"""Shared CDR visit-data loading and cleaning for Tasks 2 and 3."""
from pathlib import Path
import pandas as pd

# Dementia visit data
NUMERIC_ATTRIBUTES = (
    "delay",
    "age",
    "YOE",
    "MMSE",
    "eTIV",
    "nWBV",
    "ASF",
)
TEXT_ATTRIBUTES = ("ID", "MRI_ID")

_EXPECTED_COLUMNS = {
    "ID",
    "MRI_ID",
    "visit",
    "delay",
    "sex",
    "hand",
    "age",
    "YOE",
    "SES",
    "MMSE",
    "CDR",
    "eTIV",
    "nWBV",
    "ASF",
}
_VISIT_COLUMNS = [
    "ID",
    "MRI_ID",
    "visit",
    "delay",
    "sex",
    "hand",
    "age",
    "YOE",
    "SES",
    "MMSE",
    "CDR",
    "eTIV",
    "nWBV",
    "ASF",
]
_MISSING_VALUES = {"", "na", "n/a", "nan", "null", "?"}
_CDR_FIXES = {
    "midl": "mild",
    "very midl": "very mild",
    "very miid": "very mild",
    "very mild": "very mild",
    "vry mild": "very mild",
}


def _clean_numeric_column(data: pd.DataFrame, column: str) -> None:
    """Convert a numeric column after fixing decimal-comma entry errors."""
    values = data[column].astype("string").str.strip().str.replace(",", ".", regex=False)
    converted = pd.to_numeric(values, errors="coerce")
    invalid = values.notna() & converted.isna()
    if invalid.any():
        bad_values = sorted(values[invalid].dropna().unique().tolist())
        raise ValueError(f"Invalid values in {column}: {bad_values}")
    data[column] = converted


def load_dementia_data(
    visits_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load, clean, type, and combine all dementia visit records."""
    visits_path = Path(visits_dir) if visits_dir is not None else Path(__file__).resolve().parents[1] / "data" / "visits"
    files = sorted(visits_path.glob("visit-*.csv"))
    if not files:
        raise FileNotFoundError(f"No visit CSV files found in {visits_path}")

    frames = []
    for file_path in files:
        frame = pd.read_csv(file_path, dtype="string", keep_default_na=False)
        frame.columns = frame.columns.str.strip()
        missing_columns = _EXPECTED_COLUMNS.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{file_path.name} is missing columns: {sorted(missing_columns)}"
            )

        frame = frame[_VISIT_COLUMNS]
        for column in frame.columns:
            frame[column] = frame[column].str.strip()
            frame[column] = frame[column].mask(
                frame[column].str.lower().isin(_MISSING_VALUES), pd.NA
            )
        frame["source_file"] = file_path.name
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)

    # Keep identifiers as text so leading zeroes are not lost.
    data["ID"] = data["ID"].str.zfill(4)
    data["MRI_ID"] = data["MRI_ID"].str.replace(
        r"^(\d+)_MR(\d+)$",
        lambda match: f"{match.group(1).zfill(4)}_MR{match.group(2)}",
        regex=True,
    )

    data["CDR"] = data["CDR"].str.lower().replace(_CDR_FIXES)
    valid_cdr = {"none", "very mild", "mild", "moderate"}
    invalid_cdr = data["CDR"].notna() & ~data["CDR"].isin(valid_cdr)
    if invalid_cdr.any():
        raise ValueError(f"Invalid CDR values: {sorted(data.loc[invalid_cdr, 'CDR'].unique())}")

    for column in NUMERIC_ATTRIBUTES:
        _clean_numeric_column(data, column)
        data[column] = data[column].astype("Float64")

    # These are integer-valued measures but remain nullable.
    for column in ("visit", "delay", "age", "YOE", "SES", "MMSE", "eTIV"):
        data[column] = data[column].astype("Int64")

    for column in TEXT_ATTRIBUTES + ("sex", "hand", "source_file"):
        data[column] = data[column].astype("string")

    data["visit"] = pd.Categorical(
        data["visit"], categories=sorted(data["visit"].dropna().unique()), ordered=True
    )
    data["SES"] = pd.Categorical(
        data["SES"], categories=sorted(data["SES"].dropna().unique()), ordered=True
    )
    data["CDR"] = pd.Categorical(
        data["CDR"],
        categories=["none", "very mild", "mild", "moderate"],
        ordered=True,
    )
    for column in ("sex", "hand", "source_file"):
        data[column] = data[column].astype("category")

    return data.sort_values(["ID", "visit"], ignore_index=True)


def _follow_up_records(data: pd.DataFrame) -> pd.DataFrame:
    """Return follow-up records with an observed dementia rating."""
    follow_up = data.loc[
        (data["visit"].notna())
        & (data["visit"].astype("int64") > 1)
        & data["CDR"].notna()
    ].copy()
    follow_up["cdr_score"] = follow_up["CDR"].cat.codes.astype(float)
    return follow_up
