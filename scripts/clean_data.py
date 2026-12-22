from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "raw_data" / "nav_history.csv"
OUTPUT_PATH = PROJECT_ROOT / "cleaned_data" / "nav_history_cleaned.csv"


def standardize_column_name(column: str) -> str:
    column = column.strip().lower()
    column = re.sub(r"[^a-z0-9]+", "_", column)
    return column.strip("_")


def clean_data() -> None:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}. "
            "Place the source CSV at raw_data/nav_history.csv."
        )

    data = pd.read_csv(INPUT_PATH, dtype="string")
    initial_rows = len(data)
    data.columns = [standardize_column_name(column) for column in data.columns]

    required_columns = {"amfi_code", "date", "nav"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    data["amfi_code"] = data["amfi_code"].str.strip()
    data["amfi_code"] = data["amfi_code"].mask(data["amfi_code"] == "")

    parsed_dates = pd.to_datetime(data["date"], errors="coerce")
    data["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    for column in data.columns.difference(["amfi_code", "date"]):
        cleaned_values = (
            data[column]
            .str.replace(r"[₹%,]", "", regex=True)
            .str.strip()
        )
        data[column] = pd.to_numeric(cleaned_values, errors="coerce").astype(float)

    valid_rows = (
        data["amfi_code"].notna()
        & data["date"].notna()
        & data["nav"].notna()
        & (data["nav"] > 0)
    )
    data = data.loc[valid_rows].copy()

    data = data.drop_duplicates(subset=["amfi_code", "date"], keep="last")
    data = data.sort_values(["amfi_code", "date"], ascending=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    min_date = data["date"].min() if not data.empty else "N/A"
    max_date = data["date"].max() if not data.empty else "N/A"
    print(f"Initial rows: {initial_rows}")
    print(f"Rows dropped: {initial_rows - len(data)}")
    print(f"Final rows: {len(data)}")
    print(f"Date range: {min_date} to {max_date}")
    print(f"Cleaned file: {OUTPUT_PATH}")


if __name__ == "__main__":
    clean_data()
