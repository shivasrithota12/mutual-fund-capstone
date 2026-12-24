from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = PROJECT_ROOT / "cleaned_data" / "fund_performance_summary.csv"
NAV_PATH = PROJECT_ROOT / "cleaned_data" / "nav_history_cleaned.csv"
OUTPUT_DIR = PROJECT_ROOT / "eda_outputs"

METRIC_COLUMNS = [
    "1y_absolute_return",
    "3y_absolute_return",
    "overall_absolute_return",
    "1y_cagr",
    "3y_cagr",
    "overall_cagr",
    "annualized_volatility",
    "max_drawdown",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Summary file not found: {SUMMARY_PATH}")
    if not NAV_PATH.is_file():
        raise FileNotFoundError(f"NAV file not found: {NAV_PATH}")

    summary = pd.read_csv(
        SUMMARY_PATH, dtype={"amfi_code": "string"}
    )
    nav = pd.read_csv(NAV_PATH, dtype={"amfi_code": "string"})

    required_summary_columns = {"amfi_code", *METRIC_COLUMNS}
    missing_summary_columns = required_summary_columns.difference(summary.columns)
    if missing_summary_columns:
        raise ValueError(
            "Summary CSV is missing required columns: "
            + ", ".join(sorted(missing_summary_columns))
        )

    required_nav_columns = {"amfi_code", "date", "nav"}
    missing_nav_columns = required_nav_columns.difference(nav.columns)
    if missing_nav_columns:
        raise ValueError(
            "NAV CSV is missing required columns: "
            + ", ".join(sorted(missing_nav_columns))
        )

    summary[METRIC_COLUMNS] = summary[METRIC_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    nav["date"] = pd.to_datetime(nav["date"], errors="coerce")
    nav["nav"] = pd.to_numeric(nav["nav"], errors="coerce")
    nav = nav.dropna(subset=["amfi_code", "date", "nav"])
    nav = nav.loc[nav["nav"] > 0].sort_values(["amfi_code", "date"])

    if summary.empty or nav.empty:
        raise ValueError("Summary and NAV CSV files must contain valid records")

    return summary, nav


def print_summary_statistics(summary: pd.DataFrame) -> pd.DataFrame:
    statistics = summary[METRIC_COLUMNS].agg(
        ["mean", "median", "min", "max", "std"]
    ).T
    statistics.index.name = "metric"
    print("Summary statistics across all funds:")
    print(statistics.to_string(float_format=lambda value: f"{value:.6f}"))
    print()
    return statistics


def save_cagr_distribution(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(
        data=summary,
        x="overall_cagr",
        bins=12,
        kde=True,
        color="#2a9d8f",
        ax=ax,
    )
    ax.set_title("Distribution of Overall CAGR")
    ax.set_xlabel("Overall CAGR")
    ax.set_ylabel("Number of Funds")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "overall_cagr_distribution.png", dpi=150)
    plt.close(fig)


def save_top_bottom_chart(summary: pd.DataFrame) -> None:
    top_ten = summary.nlargest(10, "overall_cagr").copy()
    bottom_ten = summary.nsmallest(10, "overall_cagr").copy()
    top_ten["group"] = "Top 10"
    bottom_ten["group"] = "Bottom 10"
    comparison = pd.concat([top_ten, bottom_ten], ignore_index=True)
    comparison["fund"] = comparison["amfi_code"].astype(str)
    comparison = comparison.sort_values(["group", "overall_cagr"])

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(
        data=comparison,
        x="overall_cagr",
        y="fund",
        hue="group",
        dodge=False,
        palette={"Top 10": "#2a9d8f", "Bottom 10": "#e76f51"},
        ax=ax,
    )
    ax.set_title("Top 10 vs Bottom 10 Funds by Overall CAGR")
    ax.set_xlabel("Overall CAGR")
    ax.set_ylabel("AMFI Code")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_bottom_cagr.png", dpi=150)
    plt.close(fig)


def save_risk_return_chart(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=summary,
        x="annualized_volatility",
        y="overall_cagr",
        s=90,
        color="#457b9d",
        ax=ax,
    )
    ax.set_title("Risk vs Return")
    ax.set_xlabel("Annualized Volatility")
    ax.set_ylabel("Overall CAGR")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "risk_vs_return.png", dpi=150)
    plt.close(fig)


def save_top_five_nav_trend(summary: pd.DataFrame, nav: pd.DataFrame) -> None:
    top_five_codes = summary.nlargest(5, "overall_cagr")["amfi_code"]
    top_five_nav = nav.loc[nav["amfi_code"].isin(top_five_codes)].copy()
    top_five_nav["amfi_code"] = top_five_nav["amfi_code"].astype(str)

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.lineplot(
        data=top_five_nav,
        x="date",
        y="nav",
        hue="amfi_code",
        linewidth=2,
        ax=ax,
    )
    ax.set_title("NAV Trend for Top 5 Funds by Overall CAGR")
    ax.set_xlabel("Date")
    ax.set_ylabel("NAV")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="AMFI Code")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_5_nav_trend.png", dpi=150)
    plt.close(fig)


def write_insights(summary: pd.DataFrame) -> None:
    best = summary.loc[summary["overall_cagr"].idxmax()]
    worst = summary.loc[summary["overall_cagr"].idxmin()]
    highest_volatility = summary.loc[
        summary["annualized_volatility"].idxmax()
    ]
    deepest_drawdown = summary.loc[summary["max_drawdown"].idxmin()]
    correlation = summary["annualized_volatility"].corr(
        summary["overall_cagr"]
    )

    insights = [
        f"Funds analyzed: {len(summary)}",
        (
            "Average overall CAGR: "
            f"{summary['overall_cagr'].mean():.2%}; "
            f"median: {summary['overall_cagr'].median():.2%}."
        ),
        (
            f"Highest overall CAGR: fund {best['amfi_code']} "
            f"at {best['overall_cagr']:.2%}; "
            f"lowest: fund {worst['amfi_code']} "
            f"at {worst['overall_cagr']:.2%}."
        ),
        (
            f"Highest annualized volatility: fund "
            f"{highest_volatility['amfi_code']} "
            f"at {highest_volatility['annualized_volatility']:.2%}; "
            f"deepest max drawdown: fund {deepest_drawdown['amfi_code']} "
            f"at {deepest_drawdown['max_drawdown']:.2%}."
        ),
        (
            "Correlation between annualized volatility and overall CAGR: "
            f"{correlation:.3f}."
        ),
    ]
    (OUTPUT_DIR / "eda_insights.txt").write_text(
        "\n".join(insights) + "\n", encoding="utf-8"
    )


def run_eda() -> None:
    summary, nav = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print_summary_statistics(summary)
    save_cagr_distribution(summary)
    save_top_bottom_chart(summary)
    save_risk_return_chart(summary)
    save_top_five_nav_trend(summary, nav)
    write_insights(summary)

    print(f"EDA outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_eda()
