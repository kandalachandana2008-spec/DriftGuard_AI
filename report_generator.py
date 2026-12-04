"""CSV and PDF report exports from actual analysis data."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages


def create_csv_report(ranking: pd.DataFrame) -> bytes:
    report = ranking.rename(
        columns={
            "feature": "Feature",
            "feature_type": "Feature type",
            "primary_test": "Statistical test",
            "test_statistic": "Test statistic",
            "p_value": "P-value",
            "statistical_drift": "Statistically significant drift",
            "drift_magnitude": "Drift magnitude",
            "magnitude_metric": "Magnitude metric",
            "wasserstein_distance": "Wasserstein distance",
            "risk_score": "Risk score",
            "risk_category": "Risk category",
            "recommended_action": "Recommended action",
        }
    )
    return report.to_csv(index=False).encode("utf-8-sig")


def create_pdf_report(
    ranking: pd.DataFrame,
    test_results: pd.DataFrame,
    training_rows: int,
    incoming_rows: int,
    source_label: str,
    alpha: float = 0.05,
) -> bytes:
    buffer = BytesIO()
    drift_count = int(ranking["statistical_drift"].sum()) if not ranking.empty else 0
    high_risk_count = int((ranking["risk_category"] == "High").sum()) if not ranking.empty else 0

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3), facecolor="#0b1220")
        fig.text(0.07, 0.90, "DriftGuard AI", color="white", fontsize=25, weight="bold")
        fig.text(
            0.07,
            0.84,
            "Statistical Data Drift Analysis Report",
            color="#80b5ff",
            fontsize=15,
        )
        fig.text(
            0.07,
            0.76,
            f"Data source: {source_label}\n"
            f"Training rows: {training_rows:,}    Incoming rows: {incoming_rows:,}\n"
            f"Comparable features: {len(ranking)}    Significant drift: {drift_count}    High risk: {high_risk_count}\n"
            f"Significance level: alpha = {alpha:.2f}",
            color="#dce7f7",
            fontsize=12,
            linespacing=1.8,
            va="top",
        )
        fig.text(
            0.07,
            0.52,
            "Interpretation",
            color="white",
            fontsize=14,
            weight="bold",
        )
        fig.text(
            0.07,
            0.47,
            "H0: no significant distribution change. H1: a significant change exists.\n"
            "A p-value below alpha rejects H0. Effect magnitude is reported separately so a\n"
            "large sample's statistical significance is not mistaken for practical impact.\n\n"
            "Risk score = 50 × significant-test indicator + 50 × normalized magnitude.\n"
            "Numerical magnitude uses 1 − exp(−PSI); categorical magnitude uses JS divergence\n"
            "on a 0–1 scale. Low < 30, Medium 30–69.9, High ≥ 70.",
            color="#dce7f7",
            fontsize=11,
            linespacing=1.6,
            va="top",
        )
        fig.text(
            0.07,
            0.20,
            "This report compares the supplied datasets only. It does not by itself establish\n"
            "model performance impact, causality, or a need to retrain.",
            color="#9aabc2",
            fontsize=10,
        )
        fig.add_subplot(111).set_axis_off()
        pdf.savefig(fig, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)

        plot_data = ranking.sort_values("risk_score", ascending=False)
        fig, axis = plt.subplots(
            figsize=(11.7, max(4.5, 1.2 + 0.48 * len(plot_data)))
        )
        fig.patch.set_facecolor("#0b1220")
        axis.set_facecolor("#0b1220")
        sns.barplot(
            data=plot_data,
            x="risk_score",
            y="feature",
            hue="risk_category",
            dodge=False,
            palette={"Low": "#31c48d", "Medium": "#f5a623", "High": "#ef5b67"},
            legend=False,
            ax=axis,
        )
        axis.set_xlim(0, 100)
        axis.set_xlabel("Risk score (0–100)", color="#dce7f7")
        axis.set_ylabel("")
        axis.set_title("Risk overview", color="white", loc="left", pad=16)
        axis.tick_params(colors="#dce7f7")
        for spine in axis.spines.values():
            spine.set_color("#26364d")
        pdf.savefig(fig, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)

        if not ranking.empty:
            display = ranking[
                [
                    "feature",
                    "feature_type",
                    "primary_test",
                    "p_value",
                    "drift_magnitude",
                    "risk_score",
                    "risk_category",
                ]
            ].copy()
            display.columns = [
                "Feature",
                "Type",
                "Test",
                "P-value",
                "Magnitude",
                "Risk",
                "Category",
            ]
            display["P-value"] = display["P-value"].map(
                lambda value: f"{value:.3g}" if pd.notna(value) else "N/A"
            )
            display["Magnitude"] = display["Magnitude"].map(lambda value: f"{value:.3g}")
            display["Risk"] = display["Risk"].map(lambda value: f"{value:.1f}")
            fig, axis = plt.subplots(figsize=(11.7, max(4.0, 1.1 + 0.42 * len(display))))
            fig.patch.set_facecolor("#0b1220")
            axis.set_facecolor("#0b1220")
            axis.axis("off")
            axis.set_title("Feature-wise results (ranked by risk)", color="white", loc="left", pad=18)
            table = axis.table(
                cellText=display.values,
                colLabels=display.columns,
                cellLoc="left",
                colLoc="left",
                loc="center",
                colWidths=[0.16, 0.12, 0.23, 0.10, 0.12, 0.08, 0.12],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8.5)
            table.scale(1, 1.55)
            for (row, _column), cell in table.get_celld().items():
                cell.set_edgecolor("#26364d")
                cell.set_facecolor("#152238" if row == 0 else "#0f1b2d")
                cell.get_text().set_color("#80b5ff" if row == 0 else "#dce7f7")
            pdf.savefig(fig, facecolor=fig.get_facecolor(), bbox_inches="tight")
            plt.close(fig)
        else:
            fig, axis = plt.subplots(figsize=(11.7, 4))
            axis.axis("off")
            axis.text(
                0.05,
                0.7,
                "No comparable features had enough data for statistical tests.",
                fontsize=14,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        if not ranking.empty:
            fig, axis = plt.subplots(figsize=(11.7, max(4.0, 1.0 + 0.35 * len(ranking))))
            fig.patch.set_facecolor("#0b1220")
            axis.set_facecolor("#0b1220")
            axis.axis("off")
            axis.set_title("Recommended actions", color="white", loc="left", pad=18)
            actions = [
                f"{row.feature} · {row.risk_category} risk: {row.recommended_action}"
                for row in ranking.itertuples(index=False)
            ]
            for index, action in enumerate(actions):
                axis.text(
                    0.03,
                    0.92 - index * (0.82 / max(len(actions), 1)),
                    action,
                    color="#dce7f7",
                    fontsize=10,
                    wrap=True,
                    va="top",
                )
            pdf.savefig(fig, facecolor=fig.get_facecolor(), bbox_inches="tight")
            plt.close(fig)

    return buffer.getvalue()
