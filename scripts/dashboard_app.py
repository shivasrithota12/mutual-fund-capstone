from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_DIR = PROJECT_ROOT / "cleaned_data"
NAV_PATH = CLEANED_DATA_DIR / "nav_history_cleaned.csv"
PERFORMANCE_PATH = CLEANED_DATA_DIR / "fund_performance_summary.csv"
RISK_PATH = CLEANED_DATA_DIR / "advanced_risk_metrics.csv"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    required_paths = [NAV_PATH, PERFORMANCE_PATH, RISK_PATH]
    missing_paths = [path for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing required files: "
            + ", ".join(str(path) for path in missing_paths)
        )

    nav = pd.read_csv(NAV_PATH, dtype={"amfi_code": "string"})
    performance = pd.read_csv(
        PERFORMANCE_PATH, dtype={"amfi_code": "string"}
    )
    risk = pd.read_csv(RISK_PATH, dtype={"amfi_code": "string"})

    nav["date"] = pd.to_datetime(nav["date"], errors="coerce")
    nav["nav"] = pd.to_numeric(nav["nav"], errors="coerce")
    nav = nav.dropna(subset=["amfi_code", "date", "nav"])
    nav = nav.loc[nav["nav"] > 0].sort_values(["amfi_code", "date"])

    performance["overall_cagr"] = pd.to_numeric(
        performance["overall_cagr"], errors="coerce"
    )
    performance["annualized_volatility"] = pd.to_numeric(
        performance["annualized_volatility"], errors="coerce"
    )
    performance["max_drawdown"] = pd.to_numeric(
        performance["max_drawdown"], errors="coerce"
    )

    risk["sharpe_ratio"] = pd.to_numeric(
        risk["sharpe_ratio"], errors="coerce"
    )
    risk["risk_category"] = risk["risk_category"].astype("string")

    risk_metrics = risk.drop(
        columns=[
            "overall_cagr",
            "max_drawdown",
            "annualized_volatility",
        ],
        errors="ignore",
    )
    summary = performance.merge(
        risk_metrics, on="amfi_code", how="inner", validate="one_to_one"
    )

    if summary.empty or nav.empty:
        raise ValueError("The cleaned data files contain no valid records")

    summary["amfi_code"] = summary["amfi_code"].astype(str)
    nav["amfi_code"] = nav["amfi_code"].astype(str)
    return summary, nav


def format_percentage(value: float) -> str:
    return f"{value:.2%}" if pd.notna(value) else "N/A"


def create_kpi_cards(filtered_summary: pd.DataFrame) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Funds", f"{len(filtered_summary):,}")
    col2.metric(
        "Avg Overall CAGR",
        format_percentage(filtered_summary["overall_cagr"].mean()),
    )
    col3.metric(
        "Avg Sharpe Ratio",
        (
            f"{filtered_summary['sharpe_ratio'].mean():.2f}"
            if filtered_summary["sharpe_ratio"].notna().any()
            else "N/A"
        ),
    )
    col4.metric(
        "Avg Max Drawdown",
        format_percentage(filtered_summary["max_drawdown"].mean()),
    )


def create_nav_chart(
    nav: pd.DataFrame, selected_funds: list[str]
) -> go.Figure:
    selected_nav = nav.loc[nav["amfi_code"].isin(selected_funds)]
    fig = px.line(
        selected_nav,
        x="date",
        y="nav",
        color="amfi_code",
        labels={"date": "Date", "nav": "NAV", "amfi_code": "AMFI Code"},
        title="Historical NAV Trend",
    )
    fig.update_layout(legend_title_text="AMFI Code", hovermode="x unified")
    return fig


def create_risk_return_chart(summary: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        summary,
        x="annualized_volatility",
        y="overall_cagr",
        color="risk_category",
        hover_data={
            "amfi_code": True,
            "annualized_volatility": ":.2%",
            "overall_cagr": ":.2%",
            "sharpe_ratio": ":.2f",
        },
        category_orders={
            "risk_category": ["Low", "Moderate", "High"]
        },
        labels={
            "annualized_volatility": "Annualized Volatility",
            "overall_cagr": "Overall CAGR",
            "risk_category": "Risk Category",
        },
        title="Risk vs Return",
    )
    fig.update_traces(marker={"size": 11})
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return fig


def create_top_funds_chart(summary: pd.DataFrame) -> go.Figure:
    top_cagr = summary.nlargest(10, "overall_cagr").copy()
    top_cagr["amfi_code"] = top_cagr["amfi_code"].astype(str)
    top_cagr = top_cagr.sort_values("overall_cagr", ascending=False)

    top_sharpe = summary.nlargest(10, "sharpe_ratio").copy()
    top_sharpe["amfi_code"] = top_sharpe["amfi_code"].astype(str)
    top_sharpe = top_sharpe.sort_values("sharpe_ratio", ascending=False)

    cagr_fund_order = top_cagr["amfi_code"].tolist()
    sharpe_fund_order = top_sharpe["amfi_code"].tolist()
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Top 10 by Overall CAGR", "Sharpe Ratio"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Bar(
            x=top_cagr["overall_cagr"],
            y=top_cagr["amfi_code"],
            orientation="h",
            name="Overall CAGR",
            marker_color="#2A9D8F",
            hovertemplate="Fund %{y}<br>CAGR %{x:.2%}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=top_sharpe["sharpe_ratio"],
            y=top_sharpe["amfi_code"],
            orientation="h",
            name="Sharpe Ratio",
            marker_color="#457B9D",
            hovertemplate="Fund %{y}<br>Sharpe %{x:.2f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(
        title_text="AMFI Code",
        categoryorder="array",
        categoryarray=cagr_fund_order,
        type="category",
        autorange="reversed",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="AMFI Code",
        categoryorder="array",
        categoryarray=sharpe_fund_order,
        type="category",
        autorange="reversed",
        row=1,
        col=2,
    )
    fig.update_layout(
        title_text="Top 10 Funds by Overall CAGR and Sharpe Ratio",
        showlegend=False,
        height=600,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Mutual Fund Analytics Dashboard",
        page_icon="📈",
        layout="wide",
    )
    st.title("Mutual Fund Analytics Dashboard")
    st.caption(
        "Interactive performance and risk analysis across cleaned NAV data."
    )

    try:
        summary, nav = load_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    st.sidebar.header("Filters")
    risk_options = ["Low", "Moderate", "High"]
    selected_risk_categories = st.sidebar.multiselect(
        "Risk Category",
        options=risk_options,
        default=risk_options,
    )

    risk_filtered = summary.loc[
        summary["risk_category"].isin(selected_risk_categories)
    ]
    fund_options = sorted(risk_filtered["amfi_code"].unique().tolist())
    selected_funds = st.sidebar.multiselect(
        "Fund selector (amfi_code)",
        options=fund_options,
        default=fund_options,
    )

    filtered_summary = risk_filtered.loc[
        risk_filtered["amfi_code"].isin(selected_funds)
    ]

    if filtered_summary.empty:
        st.warning("Select at least one risk category and fund.")
        st.stop()

    create_kpi_cards(filtered_summary)

    st.subheader("Historical NAV Trend")
    st.plotly_chart(
        create_nav_chart(nav, selected_funds),
        width="stretch",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            create_risk_return_chart(filtered_summary),
            width="stretch",
        )
    with col2:
        st.plotly_chart(
            create_top_funds_chart(filtered_summary),
            width="stretch",
        )

    st.subheader("Full Performance and Risk Summary")
    percentage_columns = [
        column
        for column in filtered_summary.columns
        if (
            column.endswith("_return")
            or column.endswith("_cagr")
            or column in {
                "annualized_volatility",
                "max_drawdown",
                "historical_var_95",
                "historical_cvar_95",
                "latest_rolling_90d_volatility",
                "average_rolling_90d_volatility",
            }
        )
    ]
    column_config = {
        column: st.column_config.NumberColumn(format="percent")
        for column in percentage_columns
    }
    st.dataframe(
        filtered_summary,
        width="stretch",
        hide_index=True,
        column_config=column_config,
    )


if __name__ == "__main__":
    main()
