"""
Dark-themed interactive Plotly visualizations for TrafficGuard AI (Simarjeet Singh).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import RISK_COLORS, RISK_LABELS, SEVERITY_COLORS, THEME_COLORS


def apply_dark_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent TrafficGuard AI dark navy/charcoal styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=THEME_COLORS["text"])),
        paper_bgcolor="rgba(17, 24, 39, 0.0)",
        plot_bgcolor="rgba(17, 24, 39, 0.55)",
        font=dict(color=THEME_COLORS["text"], family="sans-serif"),
        height=height,
        margin=dict(l=40, r=20, t=48, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=THEME_COLORS["muted"])),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#1E293B"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#1E293B"),
    )
    return fig


def plot_severity_distribution(sev_counts: dict) -> go.Figure:
    labels = [f"Severity {k}" for k in sorted(sev_counts.keys(), key=lambda x: int(x))]
    values = [sev_counts[k] for k in sorted(sev_counts.keys(), key=lambda x: int(x))]
    colors = [SEVERITY_COLORS.get(int(k), THEME_COLORS["primary"]) for k in sorted(sev_counts.keys(), key=lambda x: int(x))]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color="#0B1120", width=2)),
                textinfo="label+percent",
            )
        ]
    )
    return apply_dark_theme(fig, "Accident Severity Distribution", height=360)


def plot_hourly_trend(hourly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=hourly_df["Hour"],
            y=hourly_df["Accidents"],
            name="Accidents",
            marker_color=THEME_COLORS["primary"],
            opacity=0.85,
        )
    )
    fig = apply_dark_theme(fig, "Accidents by Hour of Day", height=360)
    fig.update_xaxes(title="Hour (0–23)", dtick=2)
    fig.update_yaxes(title="Accident Count")
    return fig


def plot_daily_trend(daily_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        daily_df,
        x="DayName",
        y="Accidents",
        color="Avg_Severity",
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
    )
    fig = apply_dark_theme(fig, "Accidents by Day of Week", height=360)
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Accident Count")
    return fig


def plot_monthly_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        monthly_df,
        x="Month",
        y="Accidents",
        markers=True,
    )
    fig.update_traces(line=dict(color=THEME_COLORS["primary"], width=3), marker=dict(size=8))
    fig = apply_dark_theme(fig, "Monthly Accident Trend", height=360)
    fig.update_xaxes(title="Month (1–12)", dtick=1)
    return fig


def plot_yearly_trend(yearly_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        yearly_df,
        x="Year",
        y="Accidents",
        text_auto=True,
    )
    fig.update_traces(marker_color=THEME_COLORS["secondary"])
    fig = apply_dark_theme(fig, "Yearly Accident Volume", height=360)
    return fig


def plot_weather_distribution(weather_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        weather_df.sort_values("Accidents", ascending=True),
        x="Accidents",
        y="Weather",
        orientation="h",
        color="Avg_Severity",
        color_continuous_scale=["#38BDF8", "#F59E0B", "#EF4444"],
    )
    fig = apply_dark_theme(fig, "Accidents by Weather Category", height=380)
    fig.update_yaxes(title="")
    return fig


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    return apply_dark_theme(fig, "Numerical Feature Correlation Matrix", height=460)


def plot_confusion_matrix(cm: list[list[int]], model_name: str) -> go.Figure:
    z = np.array(cm)
    fig = px.imshow(
        z,
        x=RISK_LABELS,
        y=RISK_LABELS,
        text_auto=True,
        color_continuous_scale="Blues",
    )
    fig = apply_dark_theme(fig, f"Confusion Matrix — {model_name}", height=360)
    fig.update_xaxes(title="Predicted Risk")
    fig.update_yaxes(title="Actual Risk")
    return fig


def plot_model_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    melted = metrics_df.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="model_name",
        y="Score",
        color="Metric",
        barmode="group",
    )
    fig = apply_dark_theme(fig, "Model Performance Comparison", height=420)
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Score (0–1)", range=[0, 1.05])
    return fig
