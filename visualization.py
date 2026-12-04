"""Interactive Plotly visualizations used by the dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


BLUE = "#2563EB"
CYAN = "#0891B2"
TEXT = "#263445"
GRID = "#E2E8F0"


def distribution_comparison(
    training: pd.DataFrame, incoming: pd.DataFrame, feature: str, feature_type: str
) -> go.Figure:
    if feature_type == "Numerical":
        comparison = pd.DataFrame(
            {
                "Value": pd.concat(
                    [training[feature], incoming[feature]], ignore_index=True
                ).astype(float),
                "Dataset": ["Training"] * len(training) + ["Incoming"] * len(incoming),
            }
        )
        fig = px.histogram(
            comparison,
            x="Value",
            color="Dataset",
            barmode="overlay",
            histnorm="probability density",
            marginal="box",
            opacity=0.62,
            color_discrete_map={"Training": BLUE, "Incoming": CYAN},
            title=f"Distribution comparison · {feature}",
        )
        fig.update_traces(marker_line_width=0)
    else:
        train_counts = training[feature].value_counts(normalize=True).rename("Share")
        incoming_counts = incoming[feature].value_counts(normalize=True).rename("Share")
        comparison = pd.concat(
            [train_counts.rename("Training"), incoming_counts.rename("Incoming")], axis=1
        ).fillna(0)
        comparison.index.name = "Category"
        comparison = comparison.reset_index().melt(
            id_vars="Category", var_name="Dataset", value_name="Share"
        )
        fig = px.bar(
            comparison,
            x="Category",
            y="Share",
            color="Dataset",
            barmode="group",
            color_discrete_map={"Training": BLUE, "Incoming": CYAN},
            title=f"Category share comparison · {feature}",
        )
        fig.update_layout(yaxis_tickformat=".0%")
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color=TEXT,
        legend_title_text="",
        margin=dict(l=20, r=20, t=55, b=20),
        xaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID),
    )
    return fig


def correlation_heatmap(
    correlation: pd.DataFrame, title: str, *, fixed_range: bool = True
) -> go.Figure:
    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1 if fixed_range else None,
        zmax=1 if fixed_range else None,
        aspect="auto",
        title=title,
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color=TEXT,
        margin=dict(l=15, r=15, t=55, b=15),
        xaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID),
    )
    return fig


def risk_bar_chart(ranking: pd.DataFrame) -> go.Figure:
    chart_data = ranking.sort_values("risk_score", ascending=True)
    colors = {"Low": "#31c48d", "Medium": "#f5a623", "High": "#ef5b67"}
    fig = go.Figure(
        go.Bar(
            x=chart_data["risk_score"],
            y=chart_data["feature"],
            orientation="h",
            marker_color=[
                colors.get(category, BLUE) for category in chart_data["risk_category"]
            ],
            text=chart_data["risk_score"].map(lambda value: f"{value:.1f}"),
            textposition="outside",
            hovertemplate="%{y}<br>Risk score %{x:.1f}/100<extra></extra>",
        )
    )
    fig.update_layout(
        title="Feature risk ranking",
        xaxis_title="Risk score (0–100)",
        xaxis_range=[0, min(110, max(100, chart_data["risk_score"].max() + 10))],
        yaxis_title="",
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color=TEXT,
        margin=dict(l=20, r=40, t=55, b=20),
        xaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID),
    )
    return fig
