"""
Exploratory Data Analysis computations (Ramneet Singh).
Computes actual dataset aggregations for temporal, weather, road, and correlation analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def compute_eda_summary(df: pd.DataFrame) -> dict:
    """Compute core EDA summary metrics from the active DataFrame."""
    sev_counts = (
        df["Severity"].value_counts().sort_index().to_dict()
        if "Severity" in df.columns
        else {}
    )
    risk_counts = (
        df["Risk_Level"].value_counts().to_dict()
        if "Risk_Level" in df.columns
        else {}
    )
    return {
        "total_records": len(df),
        "unique_states": int(df["State"].nunique()) if "State" in df.columns else 0,
        "unique_cities": int(df["City"].nunique()) if "City" in df.columns else 0,
        "severity_counts": sev_counts,
        "risk_counts": risk_counts,
        "avg_severity": round(float(df["Severity"].mean()), 3) if "Severity" in df.columns else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
    }


def accidents_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    if "Hour" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("Hour")
        .agg(Accidents=("Severity", "count"), Avg_Severity=("Severity", "mean"))
        .reset_index()
        .sort_values("Hour")
    )


def accidents_by_day(df: pd.DataFrame) -> pd.DataFrame:
    if "DayName" not in df.columns:
        return pd.DataFrame()
    agg = (
        df.groupby("DayName")
        .agg(Accidents=("Severity", "count"), Avg_Severity=("Severity", "mean"))
        .reset_index()
    )
    agg["DayName"] = pd.Categorical(agg["DayName"], categories=DAY_ORDER, ordered=True)
    return agg.sort_values("DayName")


def accidents_by_month(df: pd.DataFrame) -> pd.DataFrame:
    if "Month" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("Month")
        .agg(Accidents=("Severity", "count"), Avg_Severity=("Severity", "mean"))
        .reset_index()
        .sort_values("Month")
    )


def accidents_by_year(df: pd.DataFrame) -> pd.DataFrame:
    if "Year" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("Year")
        .agg(Accidents=("Severity", "count"), Avg_Severity=("Severity", "mean"))
        .reset_index()
        .sort_values("Year")
    )


def weather_distribution(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    col = "Weather_Category" if "Weather_Category" in df.columns else "Weather_Condition"
    if col not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby(col)
        .agg(Accidents=("Severity", "count"), Avg_Severity=("Severity", "mean"))
        .reset_index()
        .rename(columns={col: "Weather"})
        .sort_values("Accidents", ascending=False)
        .head(top_n)
    )


def road_feature_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze accident counts and mean severity across boolean road features."""
    candidates = [
        "Junction", "Traffic_Signal", "Crossing", "Stop",
        "Station", "Railway", "Roundabout", "Bump", "Give_Way", "Amenity",
    ]
    rows = []
    for col in candidates:
        if col in df.columns:
            true_df = df[df[col] == True]  # noqa: E712
            rows.append(
                {
                    "Feature": col,
                    "Accidents_Present": int(len(true_df)),
                    "Share_Pct": round(len(true_df) / max(len(df), 1) * 100, 2),
                    "Avg_Severity_Present": round(float(true_df["Severity"].mean()), 3)
                    if len(true_df) > 0
                    else 0.0,
                }
            )
    return pd.DataFrame(rows).sort_values("Accidents_Present", ascending=False)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for key numerical features."""
    num_cols = [
        c for c in [
            "Severity", "Temperature(F)", "Humidity(%)", "Pressure(in)",
            "Visibility(mi)", "Wind_Speed(mph)", "Hour", "IsWeekend",
            "IsRushHour", "Road_Feature_Count",
        ]
        if c in df.columns
    ]
    if len(num_cols) < 2:
        return pd.DataFrame()
    return df[num_cols].corr().round(3)


def state_distribution(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    if "State" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("State")
        .agg(Accidents=("Severity", "count"), Avg_Severity=("Severity", "mean"))
        .reset_index()
        .sort_values("Accidents", ascending=False)
        .head(top_n)
    )
