"""
Dataset validation and consistency checks (Ramneet Singh).
"""

from __future__ import annotations

import pandas as pd


REQUIRED_CORE_COLUMNS = ["Severity", "Start_Time", "Start_Lat", "Start_Lng"]


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate schema, coordinate bounds, severity labels, missing values, and duplicates.
    Returns a structured dictionary suitable for UI display and unit tests.
    """
    issues: list[str] = []
    missing_req = [c for c in REQUIRED_CORE_COLUMNS if c not in df.columns]
    if missing_req:
        issues.append(f"Missing required columns: {missing_req}")

    n_rows, n_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["ID"].duplicated().sum()) if "ID" in df.columns else 0

    invalid_lat = 0
    invalid_lng = 0
    if "Start_Lat" in df.columns:
        lat = pd.to_numeric(df["Start_Lat"], errors="coerce")
        invalid_lat = int(((lat < -90) | (lat > 90) | lat.isna()).sum())
    if "Start_Lng" in df.columns:
        lng = pd.to_numeric(df["Start_Lng"], errors="coerce")
        invalid_lng = int(((lng < -180) | (lng > 180) | lng.isna()).sum())

    if invalid_lat > 0:
        issues.append(f"Found {invalid_lat} invalid/missing latitude values.")
    if invalid_lng > 0:
        issues.append(f"Found {invalid_lng} invalid/missing longitude values.")

    invalid_severity = 0
    if "Severity" in df.columns:
        sev = pd.to_numeric(df["Severity"], errors="coerce")
        invalid_severity = int((~sev.isin([1, 2, 3, 4])).sum())
        if invalid_severity > 0:
            issues.append(f"Found {invalid_severity} invalid Severity values outside 1..4.")

    missing_summary = (
        pd.DataFrame(
            {
                "Column": df.columns,
                "Missing_Count": df.isna().sum().values,
                "Missing_Pct": (df.isna().mean().values * 100).round(2),
                "Dtype": [str(dt) for dt in df.dtypes.values],
            }
        )
        .sort_values("Missing_Count", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "is_valid": len(missing_req) == 0 and invalid_severity == 0,
        "rows": n_rows,
        "columns": n_cols,
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "invalid_lat": invalid_lat,
        "invalid_lng": invalid_lng,
        "invalid_severity": invalid_severity,
        "total_missing_cells": int(df.isna().sum().sum()),
        "issues": issues,
        "missing_summary": missing_summary,
    }
