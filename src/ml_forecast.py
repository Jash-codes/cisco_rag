from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.config import OUTPUT_DIR


def train_and_forecast_2026(
    csv_path: Path = OUTPUT_DIR / "cisco_financial_highlights_5yr.csv",
    output_dir: Path = OUTPUT_DIR,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Load the RAG-generated 5-year CSV, engineer time-trend features,
    train Ridge Regression models, and predict FY2026 major financial metrics.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"RAG CSV not found at {csv_path}. Run analytics first.")

    df = pd.read_csv(csv_path).sort_values("fiscal_year").reset_index(drop=True)

    targets = ["total_revenue_musd", "product_revenue_musd", "services_revenue_musd"]

    available_targets = [
        t for t in targets if t in df.columns and df[t].notna().sum() >= 3
    ]

    if not available_targets:
        raise ValueError("Insufficient non-null financial rows in CSV to train ML model.")

    df["year_idx"] = df["fiscal_year"] - df["fiscal_year"].min()

    next_year = int(df["fiscal_year"].max()) + 1
    next_year_idx = int(df["year_idx"].max()) + 1

    forecast_row: Dict[str, object] = {
        "fiscal_year": next_year,
        "record_type": "ML_Forecast",
    }

    metrics_summary: Dict[str, float] = {}

    df["record_type"] = "Actual_RAG"

    for col in available_targets:
        sub = df[["year_idx", col]].dropna()

        X = sub[["year_idx"]].values
        y = sub[col].values

        # Ridge regression prevents extreme slopes on small 5-year financial series
        model = Ridge(alpha=1.0)
        model.fit(X, y)

        in_sample_preds = model.predict(X)
        mae = float(mean_absolute_error(y, in_sample_preds))
        pred_2026 = float(model.predict(np.array([[next_year_idx]]))[0])

        forecast_row[col] = round(pred_2026, 2)
        metrics_summary[f"{col}_mae"] = round(mae, 2)

    combined_df = pd.concat(
        [
            df[["fiscal_year", "record_type", *available_targets]],
            pd.DataFrame([forecast_row]),
        ],
        ignore_index=True,
    )

    forecast_csv = output_dir / "cisco_2026_forecast.csv"
    combined_df.to_csv(forecast_csv, index=False)

    print(f"Saved FY2026 ML forecast CSV to: {forecast_csv}")

    fig, ax = plt.subplots(figsize=(9, 5))

    actuals = combined_df[combined_df["record_type"] == "Actual_RAG"]
    fcst = combined_df[combined_df["record_type"] == "ML_Forecast"]

    for col, label, color in [
        ("total_revenue_musd", "Total Revenue", "#049FD9"),
        ("product_revenue_musd", "Product Revenue", "#005073"),
        ("services_revenue_musd", "Services Revenue", "#6CC04A"),
    ]:
        if col not in combined_df.columns:
            continue

        ax.plot(
            actuals["fiscal_year"],
            actuals[col],
            marker="o",
            linewidth=2.2,
            color=color,
            label=f"{label} (Actual)",
        )

        last_yr = actuals["fiscal_year"].iloc[-1]
        last_val = actuals[col].iloc[-1]
        fcst_yr = fcst["fiscal_year"].iloc[0]
        fcst_val = fcst[col].iloc[0]

        ax.plot(
            [last_yr, fcst_yr],
            [last_val, fcst_val],
            linestyle="--",
            marker="*",
            markersize=11,
            color=color,
            label=f"{label} (2026 Forecast)",
        )

    ax.set_title(
        "Cisco Systems: FY2021–FY2025 RAG Actuals & FY2026 ML Forecast",
        fontsize=13,
        pad=12,
    )

    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Revenue ($ Millions USD)")
    ax.set_xticks(combined_df["fiscal_year"].tolist())
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2)

    chart_path = output_dir / "cisco_2026_forecast.png"

    plt.tight_layout()
    plt.savefig(chart_path, dpi=200)
    plt.close()

    print(f"Saved FY2026 ML forecast chart to: {chart_path}")

    return combined_df, metrics_summary