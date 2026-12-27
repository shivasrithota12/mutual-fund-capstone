from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "cleaned_data" / "nav_history_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "cleaned_data" / "advanced_risk_metrics.csv"
CHART_PATH = PROJECT_ROOT / "eda_outputs" / "risk_metrics_comparison.png"
RISK_FREE_RATE = 0.06
TRADING_DAYS_PER_YEAR = 252
ROLLING_WINDOW = 90


def calculate_overall_cagr(fund_data: pd.DataFrame) -> float:
    start_nav = float(fund_data["nav"].iloc[0])
    end_nav = float(fund_data["nav"].iloc[-1])
    elapsed_days = (
        fund_data["date"].iloc[-1] - fund_data["date"].iloc[0]
    ).days
    if start_nav <= 0 or end_nav <= 0 or elapsed_days <= 0:
        return np.nan
    return (end_nav / start_nav) ** (365.25 / elapsed_days) - 1


def calculate_fund_metrics(
    fund_data: pd.DataFrame, amfi_code: str
) -> pd.Series:
    fund_data = fund_data.sort_values("date").copy()
    daily_returns = fund_data["nav"].pct_change().dropna()

    annualized_volatility = (
        daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    daily_risk_free_rate = RISK_FREE_RATE / TRADING_DAYS_PER_YEAR
    excess_returns = daily_returns - daily_risk_free_rate

    sharpe_ratio = np.nan
    if daily_returns.std() > 0:
        sharpe_ratio = (
            excess_returns.mean() / daily_returns.std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    downside_returns = daily_returns[daily_returns < 0]
    downside_deviation = downside_returns.std()
    sortino_ratio = np.nan
    if downside_deviation > 0:
        sortino_ratio = (
            excess_returns.mean() / downside_deviation
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    cumulative_max = fund_data["nav"].cummax()
    drawdown = fund_data["nav"] / cumulative_max - 1
    max_drawdown = drawdown.min()
    overall_cagr = calculate_overall_cagr(fund_data)
    calmar_ratio = np.nan
    if pd.notna(max_drawdown) and max_drawdown < 0:
        calmar_ratio = overall_cagr / abs(max_drawdown)

    var_95 = daily_returns.quantile(0.05)
    cvar_95 = daily_returns[daily_returns <= var_95].mean()

    rolling_volatility = (
        daily_returns.rolling(ROLLING_WINDOW).std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
    )

    return pd.Series(
        {
            "amfi_code": amfi_code,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "overall_cagr": overall_cagr,
            "max_drawdown": max_drawdown,
            "calmar_ratio": calmar_ratio,
            "historical_var_95": var_95,
            "historical_cvar_95": cvar_95,
            "latest_rolling_90d_volatility": rolling_volatility.iloc[-1],
            "average_rolling_90d_volatility": rolling_volatility.mean(),
        }
    )


def assign_risk_categories(metrics: pd.DataFrame) -> pd.DataFrame:
    low_threshold = metrics["annualized_volatility"].quantile(1 / 3)
    high_threshold = metrics["annualized_volatility"].quantile(2 / 3)
    metrics["risk_category"] = np.select(
        [
            metrics["annualized_volatility"] <= low_threshold,
            metrics["annualized_volatility"] <= high_threshold,
        ],
        ["Low", "Moderate"],
        default="High",
    )
    return metrics


def save_comparison_chart(metrics: pd.DataFrame) -> None:
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=metrics,
        x="sharpe_ratio",
        y="sortino_ratio",
        hue="risk_category",
        hue_order=["Low", "Moderate", "High"],
        palette={"Low": "#2a9d8f", "Moderate": "#e9c46a", "High": "#e76f51"},
        s=90,
        ax=ax,
    )
    ax.axline((0, 0), slope=1, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Sharpe vs Sortino Ratio")
    ax.set_xlabel("Sharpe Ratio")
    ax.set_ylabel("Sortino Ratio")
    ax.legend(title="Risk Category")
    fig.tight_layout()
    fig.savefig(CHART_PATH, dpi=150)
    plt.close(fig)


def calculate_advanced_metrics() -> pd.DataFrame:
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
    data = data.loc[data["nav"] > 0].sort_values(["amfi_code", "date"])

    if data.empty:
        raise ValueError("No valid NAV records found")

    metrics = pd.DataFrame(
        [
            calculate_fund_metrics(fund_data, amfi_code)
            for amfi_code, fund_data in data.groupby("amfi_code", sort=True)
        ]
    )
    metrics = metrics[
        [
            "amfi_code",
            "sharpe_ratio",
            "sortino_ratio",
            "overall_cagr",
            "max_drawdown",
            "calmar_ratio",
            "historical_var_95",
            "historical_cvar_95",
            "annualized_volatility",
            "latest_rolling_90d_volatility",
            "average_rolling_90d_volatility",
        ]
    ]
    metrics = assign_risk_categories(metrics)
    metrics["amfi_code"] = metrics["amfi_code"].astype(str)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT_PATH, index=False)
    save_comparison_chart(metrics)

    top_five = metrics.nlargest(5, "sharpe_ratio")
    print("Top 5 funds by Sharpe Ratio:")
    print(
        top_five[["amfi_code", "sharpe_ratio"]].to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        )
    )
    print(f"\nAdvanced risk metrics: {OUTPUT_PATH}")
    print(f"Comparison chart: {CHART_PATH}")

    return metrics


if __name__ == "__main__":
    calculate_advanced_metrics()
