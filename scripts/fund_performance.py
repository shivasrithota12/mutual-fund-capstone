from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "cleaned_data" / "nav_history_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "cleaned_data" / "fund_performance_summary.csv"
TRADING_DAYS_PER_YEAR = 252


def calculate_period_returns(
    fund_data: pd.DataFrame, years: int | None
) -> tuple[float, float]:
    if years is None:
        start_row = fund_data.iloc[0]
    else:
        cutoff_date = fund_data["date"].iloc[-1] - pd.DateOffset(years=years)
        period_data = fund_data.loc[fund_data["date"] >= cutoff_date]
        if period_data.empty:
            return np.nan, np.nan
        start_row = period_data.iloc[0]

    end_row = fund_data.iloc[-1]
    start_nav = float(start_row["nav"])
    end_nav = float(end_row["nav"])
    if start_nav <= 0 or end_nav <= 0:
        return np.nan, np.nan

    absolute_return = end_nav / start_nav - 1
    elapsed_days = (end_row["date"] - start_row["date"]).days
    if elapsed_days <= 0:
        return absolute_return, np.nan

    cagr = (end_nav / start_nav) ** (365.25 / elapsed_days) - 1
    return absolute_return, cagr


def calculate_fund_performance(
    fund_data: pd.DataFrame, amfi_code: str
) -> pd.Series:
    fund_data = fund_data.sort_values("date").copy()
    fund_data["daily_return"] = fund_data["nav"].pct_change()

    return_1y, cagr_1y = calculate_period_returns(fund_data, 1)
    return_3y, cagr_3y = calculate_period_returns(fund_data, 3)
    return_overall, cagr_overall = calculate_period_returns(fund_data, None)

    cumulative_max = fund_data["nav"].cummax()
    drawdown = fund_data["nav"] / cumulative_max - 1

    return pd.Series(
        {
            "amfi_code": amfi_code,
            "1y_absolute_return": return_1y,
            "1y_cagr": cagr_1y,
            "3y_absolute_return": return_3y,
            "3y_cagr": cagr_3y,
            "overall_absolute_return": return_overall,
            "overall_cagr": cagr_overall,
            "annualized_volatility": (
                fund_data["daily_return"].std() * np.sqrt(TRADING_DAYS_PER_YEAR)
            ),
            "max_drawdown": drawdown.min(),
        }
    )


def calculate_performance() -> pd.DataFrame:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH, dtype={"amfi_code": "string"})
    required_columns = {"amfi_code", "date", "nav"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["nav"] = pd.to_numeric(data["nav"], errors="coerce")
    data = data.dropna(subset=["amfi_code", "date", "nav"])
    data = data.loc[data["nav"] > 0].copy()
    data = data.sort_values(["amfi_code", "date"])

    if data.empty:
        raise ValueError("No valid NAV records found")

    summary = pd.DataFrame(
        [
            calculate_fund_performance(fund_data, amfi_code)
            for amfi_code, fund_data in data.groupby("amfi_code", sort=True)
        ]
    )
    summary["amfi_code"] = summary["amfi_code"].astype(str)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)

    top_five = summary.nlargest(5, "overall_cagr")
    print("Top 5 funds by overall CAGR:")
    print(top_five[["amfi_code", "overall_cagr"]].to_string(index=False))
    print(f"\nSummary file: {OUTPUT_PATH}")

    return summary


if __name__ == "__main__":
    calculate_performance()
