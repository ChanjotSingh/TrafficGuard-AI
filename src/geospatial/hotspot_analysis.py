"""
Hotspot ranking and geographic density analysis (Anshdeep Singh).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _estimate_cluster_area_km2(lats: np.ndarray, lngs: np.ndarray) -> float:
    """
    Estimate geographic bounding area in km^2 using equirectangular projection.
    Returns at least 0.25 km^2 to avoid division-by-zero for tight point clusters.
    """
    if len(lats) < 2:
        return 0.25
    lat_span_km = (float(lats.max()) - float(lats.min())) * 111.32
    mean_lat_rad = math.radians(float(lats.mean()))
    lng_span_km = (float(lngs.max()) - float(lngs.min())) * 111.32 * max(math.cos(mean_lat_rad), 0.1)
    area = max(lat_span_km * lng_span_km, 0.25)
    return round(area, 2)


def rank_hotspots(
    clustered_df: pd.DataFrame,
    cluster_col: str = "DBSCAN_Cluster",
    top_n: int = 25,
) -> pd.DataFrame:
    """
    Aggregate and rank accident hotspots from clustered coordinates.
    Excludes DBSCAN noise (-1).
    """
    if cluster_col not in clustered_df.columns:
        return pd.DataFrame()

    valid = clustered_df[clustered_df[cluster_col] != -1]
    if valid.empty:
        return pd.DataFrame()

    rows = []
    for cid, grp in valid.groupby(cluster_col):
        count = len(grp)
        avg_sev = float(grp["Severity"].mean()) if "Severity" in grp.columns else 0.0
        high_sev = int((grp["Severity"] >= 3).sum()) if "Severity" in grp.columns else 0
        area_km2 = _estimate_cluster_area_km2(
            grp["Start_Lat"].to_numpy(), grp["Start_Lng"].to_numpy()
        )
        density = round(count / area_km2, 2)
        state = (
            str(grp["State"].mode().iloc[0])
            if "State" in grp.columns and not grp["State"].dropna().empty
            else "N/A"
        )
        city = (
            str(grp["City"].mode().iloc[0])
            if "City" in grp.columns and not grp["City"].dropna().empty
            else "N/A"
        )
        rows.append(
            {
                "Cluster_ID": int(cid),
                "City": city,
                "State": state,
                "Accident_Count": int(count),
                "Avg_Severity": round(avg_sev, 3),
                "High_Severity_Count": high_sev,
                "Center_Lat": round(float(grp["Start_Lat"].mean()), 5),
                "Center_Lng": round(float(grp["Start_Lng"].mean()), 5),
                "Area_km2": area_km2,
                "Density_per_km2": density,
                "Hotspot_Score": round(count * avg_sev, 1),
            }
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values(["Hotspot_Score", "Accident_Count"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    ranked.insert(0, "Rank", range(1, len(ranked) + 1))
    return ranked
