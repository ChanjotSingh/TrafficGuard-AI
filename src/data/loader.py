"""
Memory-efficient dataset loader with column compatibility layer (Ramneet Singh).
Supports chunked reading of the full 2.85 GB US_Accidents_March23.csv locally
and seamless fallback to data/processed/deployment_sample.csv.gz on cloud deployments.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    COLUMN_ALIASES,
    CORE_COLUMNS,
    DATASET_PROFILE_PATH,
    DEFAULT_LOAD_SAMPLE_SIZE,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    resolve_active_dataset_path,
    resolve_raw_dataset_path,
)

OPTIMIZED_DTYPES = {
    "Severity": "int8",
    "Start_Lat": "float32",
    "Start_Lng": "float32",
    "Distance(mi)": "float32",
    "Temperature(F)": "float32",
    "Wind_Chill(F)": "float32",
    "Humidity(%)": "float32",
    "Pressure(in)": "float32",
    "Visibility(mi)": "float32",
    "Wind_Speed(mph)": "float32",
    "Precipitation(in)": "float32",
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map equivalent column names to canonical TrafficGuard AI column names."""
    rename_map: dict[str, str] = {}
    existing_lower = {c.lower(): c for c in df.columns}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
                break
            if alias.lower() in existing_lower:
                rename_map[existing_lower[alias.lower()]] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _resolve_usecols(header_cols: Iterable[str], requested: list[str] | None) -> list[str] | None:
    if requested is None:
        return None
    header_set = set(header_cols)
    cols = [c for c in requested if c in header_set]
    return cols if cols else None


def load_dataset(
    sample_size: int | None = DEFAULT_LOAD_SAMPLE_SIZE,
    stratified: bool = True,
    usecols: list[str] | None = CORE_COLUMNS,
    path: Path | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict]:
    """
    Load the traffic accident dataset efficiently.

    Parameters
    ----------
    sample_size : int or None
        Maximum rows to load. If None, loads all rows (use with caution on 7.7M rows).
    stratified : bool
        When sampling from a large CSV, sample proportionally across chunks to
        preserve temporal and severity distribution.
    usecols : list[str] or None
        Subset of columns to read for memory efficiency.
    path : Path or None
        Optional explicit path to CSV/CSV.GZ/Parquet.

    Returns
    -------
    (df, metadata) : tuple[pd.DataFrame, dict]
    """
    if path is None:
        active_path, source_mode = resolve_active_dataset_path()
    else:
        active_path = Path(path)
        source_mode = "custom"

    if not active_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {active_path}")

    if active_path.suffix == ".parquet":
        df = pd.read_parquet(active_path)
        df = standardize_columns(df)
        if sample_size is not None and len(df) > sample_size:
            df = _sample_dataframe(df, sample_size, stratified=stratified, random_state=random_state)
        meta = {
            "path": str(active_path),
            "source_mode": source_mode,
            "loaded_rows": len(df),
            "file_size_bytes": active_path.stat().st_size,
        }
        return df, meta

    header_df = pd.read_csv(active_path, nrows=0)
    resolved_cols = _resolve_usecols(header_df.columns, usecols)
    dtype_map = {k: v for k, v in OPTIMIZED_DTYPES.items() if resolved_cols is None or k in resolved_cols}

    file_size = active_path.stat().st_size
    # If small file (e.g. deployment sample) or sample_size is None and <200MB, read directly
    if file_size < 200 * 1024 * 1024:
        df = pd.read_csv(active_path, usecols=resolved_cols, dtype=dtype_map, low_memory=False)
        df = standardize_columns(df)
        if sample_size is not None and len(df) > sample_size:
            df = _sample_dataframe(df, sample_size, stratified=stratified, random_state=random_state)
        meta = {
            "path": str(active_path),
            "source_mode": source_mode,
            "loaded_rows": len(df),
            "file_size_bytes": file_size,
        }
        return df, meta

    # Large CSV (>200 MB): chunked reading with proportional sampling
    if sample_size is None:
        chunks = []
        for chunk in pd.read_csv(
            active_path, usecols=resolved_cols, dtype=dtype_map, chunksize=250_000, low_memory=False
        ):
            chunks.append(standardize_columns(chunk))
        df = pd.concat(chunks, ignore_index=True)
    else:
        # Estimate total rows from profile or ~7.73M fallback to compute per-chunk fraction
        profile = get_dataset_profile(compute_if_missing=False)
        est_total = profile.get("total_rows", 7_728_394) if profile else 7_728_394
        frac = min(1.0, (sample_size * 1.15) / max(est_total, 1))
        sampled_chunks = []
        rng = np.random.default_rng(random_state)
        for idx, chunk in enumerate(
            pd.read_csv(
                active_path, usecols=resolved_cols, dtype=dtype_map, chunksize=250_000, low_memory=False
            )
        ):
            chunk = standardize_columns(chunk)
            n_take = max(1, int(len(chunk) * frac))
            if n_take < len(chunk):
                seed = int(rng.integers(0, 1_000_000))
                chunk = chunk.sample(n=n_take, random_state=seed)
            sampled_chunks.append(chunk)
        df = pd.concat(sampled_chunks, ignore_index=True)
        if len(df) > sample_size:
            df = _sample_dataframe(df, sample_size, stratified=stratified, random_state=random_state)

    meta = {
        "path": str(active_path),
        "source_mode": source_mode,
        "loaded_rows": len(df),
        "file_size_bytes": file_size,
    }
    return df, meta


def _sample_dataframe(
    df: pd.DataFrame, sample_size: int, stratified: bool = True, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    if len(df) <= sample_size:
        return df
    if stratified and "Severity" in df.columns:
        # Proportional stratified sample by Severity
        groups = []
        for _, grp in df.groupby("Severity", sort=False):
            n_grp = max(1, int(round(len(grp) / len(df) * sample_size)))
            n_grp = min(n_grp, len(grp))
            groups.append(grp.sample(n=n_grp, random_state=random_state))
        sampled = pd.concat(groups, ignore_index=True)
        if len(sampled) > sample_size:
            sampled = sampled.sample(n=sample_size, random_state=random_state)
        return sampled.reset_index(drop=True)
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def get_dataset_profile(compute_if_missing: bool = True) -> dict | None:
    """
    Return cached full-dataset profile JSON (total rows, severity counts, missing counts,
    columns, file size). Computes it via chunked scan if missing and raw CSV exists.
    """
    if DATASET_PROFILE_PATH.exists():
        try:
            with open(DATASET_PROFILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    if not compute_if_missing:
        return None

    raw_path = resolve_raw_dataset_path()
    target_path = raw_path if raw_path is not None else (
        resolve_active_dataset_path()[0]
    )

    total_rows = 0
    severity_counts: dict[str, int] = {}
    missing_counts: pd.Series | None = None
    duplicate_estimate = 0
    columns: list[str] = []
    dtypes_str: dict[str, str] = {}

    for i, chunk in enumerate(pd.read_csv(target_path, chunksize=500_000, low_memory=False)):
        chunk = standardize_columns(chunk)
        if i == 0:
            columns = list(chunk.columns)
            dtypes_str = {col: str(dt) for col, dt in chunk.dtypes.items()}
        total_rows += len(chunk)
        if "Severity" in chunk.columns:
            vc = chunk["Severity"].value_counts().to_dict()
            for k, v in vc.items():
                key = str(int(k))
                severity_counts[key] = severity_counts.get(key, 0) + int(v)
        mc = chunk.isna().sum()
        missing_counts = mc if missing_counts is None else missing_counts + mc
        if "ID" in chunk.columns:
            duplicate_estimate += int(chunk["ID"].duplicated().sum())

    profile = {
        "file_name": target_path.name,
        "file_size_bytes": target_path.stat().st_size,
        "file_size_gb": round(target_path.stat().st_size / (1024**3), 3),
        "total_rows": int(total_rows),
        "total_columns": len(columns),
        "columns": columns,
        "dtypes": dtypes_str,
        "severity_counts": severity_counts,
        "missing_counts": {k: int(v) for k, v in missing_counts.items()} if missing_counts is not None else {},
        "duplicate_ids": int(duplicate_estimate),
    }

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    return profile
