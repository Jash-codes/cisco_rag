from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from langchain_chroma import Chroma

from src.config import OUTPUT_DIR
from src.generator import extract_fiscal_highlight, extract_risk_register


def build_multi_year_financial_df(
    vectorstore: Chroma,
    years: List[int] = [2021, 2022, 2023, 2024, 2025],
    output_dir: Path = OUTPUT_DIR,
) -> pd.DataFrame:
    """Extract structured financial highlights for FY2021-FY2025 and export to CSV."""
    rows = []

    for yr in years:
        print(f"Extracting structured financial highlights for FY{yr}...")
        highlight = extract_fiscal_highlight(vectorstore, fiscal_year=yr)
        rows.append(highlight.model_dump())

    df = pd.DataFrame(rows).sort_values("fiscal_year").reset_index(drop=True)

    csv_path = output_dir / "cisco_financial_highlights_5yr.csv"
    df.to_csv(csv_path, index=False)

    print(f"Saved 5-year financial highlights CSV to: {csv_path}")

    return df


def build_risk_register_df(
    vectorstore: Chroma,
    fiscal_year: int = 2025,
    output_dir: Path = OUTPUT_DIR,
) -> pd.DataFrame:
    """Extract structured business risks into a Pandas DataFrame and export to CSV."""
    print(f"Extracting structured Risk Register for FY{fiscal_year}...")

    register = extract_risk_register(vectorstore, fiscal_year=fiscal_year)
    rows = [r.model_dump() for r in register.risks]

    df = pd.DataFrame(rows)

    csv_path = output_dir / "cisco_risk_register.csv"
    df.to_csv(csv_path, index=False)

    print(f"Saved risk register CSV to: {csv_path}")

    return df


def plot_revenue_trend(df_financials: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> Path:
    """Plot Cisco's 5-year Total, Product, and Services revenue from the RAG CSV."""
    plot_df = df_financials.dropna(subset=["total_revenue_musd"]).copy()

    if plot_df.empty:
        raise ValueError("No valid total_revenue_musd values available to plot.")

    fig, ax = plt.subplots(figsize=(9, 5))

    years = [f"FY{int(y)}" for y in plot_df["fiscal_year"]]
    x = range(len(years))
    width = 0.25

    ax.bar(
        [i - width for i in x],
        plot_df["total_revenue_musd"],
        width=width,
        label="Total Revenue",
        color="#049FD9",
    )

    if plot_df["product_revenue_musd"].notna().all():
        ax.bar(
            x,
            plot_df["product_revenue_musd"],
            width=width,
            label="Product Revenue",
            color="#005073",
        )

    if plot_df["services_revenue_musd"].notna().all():
        ax.bar(
            [i + width for i in x],
            plot_df["services_revenue_musd"],
            width=width,
            label="Services Revenue",
            color="#6CC04A",
        )

    ax.set_title(
        "Cisco Systems 5-Year Revenue Breakdown (RAG-Extracted from 10-K PDFs)",
        fontsize=13,
        pad=12,
    )

    ax.set_ylabel("Revenue ($ Millions USD)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(years)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    chart_path = output_dir / "cisco_revenue_trend.png"

    plt.tight_layout()
    plt.savefig(chart_path, dpi=200)
    plt.close()

    print(f"Saved 5-year revenue chart to: {chart_path}")

    return chart_path