"""
Reusable data preprocessing pipeline (Ramneet Singh).
Handles missing-value treatment, duplicate removal, coordinate validation,
timestamp parsing, and outlier inspection/clipping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import standardize_columns


HIGH_MISSING_DROP_COLS = ["End_Lat", "End_Lng", "Precipitation(in)", "Wind_Chill(F)"]

NUMERIC_IMPUTE_COLS = [
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Distance(mi)",
]

CATEGORICAL_IMPUTE_COLS = [
    "Weather_Condition",
    "Wind_Direction",
    "Sunrise_Sunset",
    "City",
    "County",
    "State",
    "Street",
    "Zipcode",
    "Timezone",
]

OUTLIER_BOUNDS = {
    "Temperature(F)": (-50.0, 135.0),
    "Humidity(%)": (0.0, 100.0),
    "Pressure(in)": (25.0, 33.0),
    "Visibility(mi)": (0.0, 50.0),
    "Wind_Speed(mph)": (0.0, 120.0),
}


def preprocess_data(
    df: pd.DataFrame,
    drop_high_missing: bool = True,
    impute_missing: bool = True,
    remove_duplicates: bool = True,
    clip_outliers: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Clean and standardize a traffic accident DataFrame.

    Returns
    -------
    (cleaned_df, report) : tuple[pd.DataFrame, dict]
    """
    out = standardize_columns(df.copy())
    initial_rows = len(out)
    initial_cols = out.shape[1]
    initial_missing = int(out.isna().sum().sum())

    # 1. Remove duplicate rows / IDs
    duplicates_removed = 0
    if remove_duplicates:
        before = len(out)
        if "ID" in out.columns:
            out = out.drop_duplicates(subset=["ID"])
        out = out.drop_duplicates()
        duplicates_removed = before - len(out)

    # 2. Validate & filter coordinates and severity
    invalid_coords_removed = 0
    if "Start_Lat" in out.columns and "Start_Lng" in out.columns:
        out["Start_Lat"] = pd.to_numeric(out["Start_Lat"], errors="coerce")
        out["Start_Lng"] = pd.to_numeric(out["Start_Lng"], errors="coerce")
        valid_mask = (
            out["Start_Lat"].between(-90, 90)
            & out["Start_Lng"].between(-180, 180)
            & out["Start_Lat"].notna()
            & out["Start_Lng"].notna()
        )
        invalid_coords_removed = int((~valid_mask).sum())
        out = out.loc[valid_mask].copy()

    if "Severity" in out.columns:
        out["Severity"] = pd.to_numeric(out["Severity"], errors="coerce")
        out = out[out["Severity"].isin([1, 2, 3, 4])].copy()
        out["Severity"] = out["Severity"].astype("int8")

    # 3. Parse timestamps
    if "Start_Time" in out.columns:
        out["Start_Time"] = pd.to_datetime(out["Start_Time"], format="mixed", errors="coerce")
        out = out.dropna(subset=["Start_Time"]).copy()
    if "End_Time" in out.columns:
        out["End_Time"] = pd.to_datetime(out["End_Time"], format="mixed", errors="coerce")
        if "Start_Time" in out.columns:
            out["End_Time"] = out["End_Time"].fillna(out["Start_Time"])

    # 4. Drop high-missingness non-essential columns if requested
    dropped_cols: list[str] = []
    if drop_high_missing:
        for col in HIGH_MISSING_DROP_COLS:
            if col in out.columns:
                dropped_cols.append(col)
        if dropped_cols:
            out = out.drop(columns=dropped_cols)

    # 5. Outlier inspection & clipping
    outliers_clipped: dict[str, int] = {}
    if clip_outliers:
        for col, (lo, hi) in OUTLIER_BOUNDS.items():
            if col in out.columns:
                series = pd.to_numeric(out[col], errors="coerce")
                n_out = int(((series < lo) | (series > hi)).sum())
                if n_out > 0:
                    outliers_clipped[col] = n_out
                out[col] = series.clip(lower=lo, upper=hi).astype("float32")

    # 6. Impute remaining missing values
    imputed_summary: dict[str, str] = {}
    if impute_missing:
        for col in NUMERIC_IMPUTE_COLS:
            if col in out.columns and out[col].isna().any():
                med = float(out[col].median()) if not out[col].dropna().empty else 0.0
                out[col] = out[col].fillna(med).astype("float32")
                imputed_summary[col] = f"median ({med:.2f})"

        for col in CATEGORICAL_IMPUTE_COLS:
            if col in out.columns and out[col].isna().any():
                mode_series = out[col].mode(dropna=True)
                fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
                out[col] = out[col].fillna(fill_val)
                imputed_summary[col] = f"mode ({fill_val})"

        # Boolean road flags
        bool_cols = [
            "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
            "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
            "Traffic_Signal", "Turning_Loop",
        ]
        for col in bool_cols:
            if col in out.columns:
                out[col] = out[col].fillna(False).astype(bool)

    out = out.reset_index(drop=True)
    final_missing = int(out.isna().sum().sum())

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(out),
        "rows_removed": initial_rows - len(out),
        "initial_cols": initial_cols,
        "final_cols": out.shape[1],
        "initial_missing_cells": initial_missing,
        "final_missing_cells": final_missing,
        "duplicates_removed": duplicates_removed,
        "invalid_coords_removed": invalid_coords_removed,
        "dropped_columns": dropped_cols,
        "outliers_clipped": outliers_clipped,
        "imputed_summary": imputed_summary,
    }
    return out, report
