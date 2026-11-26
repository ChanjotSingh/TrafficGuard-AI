"""
Geospatial clustering algorithms: DBSCAN (Haversine) and K-Means (Anshdeep Singh).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

from src.config import DEFAULT_CLUSTERING_SAMPLE_SIZE, RANDOM_STATE

EARTH_RADIUS_KM = 6371.0088


def filter_valid_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows with valid numeric Start_Lat and Start_Lng coordinates."""
    out = df.copy()
    out["Start_Lat"] = pd.to_numeric(out["Start_Lat"], errors="coerce")
    out["Start_Lng"] = pd.to_numeric(out["Start_Lng"], errors="coerce")
    mask = (
        out["Start_Lat"].between(-90.0, 90.0)
        & out["Start_Lng"].between(-180.0, 180.0)
        & out["Start_Lat"].notna()
        & out["Start_Lng"].notna()
    )
    return out.loc[mask].reset_index(drop=True)


def run_dbscan(
    df: pd.DataFrame,
    eps_km: float = 5.0,
    min_samples: int = 25,
    sample_size: int = DEFAULT_CLUSTERING_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict]:
    """
    Run DBSCAN clustering using Haversine distance on radian-converted coordinates.

    Parameters
    ----------
    df : pd.DataFrame
        Input accident DataFrame containing Start_Lat and Start_Lng.
    eps_km : float
        Maximum neighborhood radius in kilometers.
    min_samples : int
        Minimum number of accidents to form a dense cluster.
    sample_size : int
        Maximum points to cluster for memory/time efficiency.
    """
    valid_df = filter_valid_coordinates(df)
    if len(valid_df) > sample_size:
        valid_df = valid_df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    coords_deg = valid_df[["Start_Lat", "Start_Lng"]].to_numpy(dtype="float64")
    coords_rad = np.radians(coords_deg)
    eps_rad = eps_km / EARTH_RADIUS_KM

    model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree")
    labels = model.fit_predict(coords_rad)
    valid_df["DBSCAN_Cluster"] = labels

    unique_labels = set(labels)
    n_clusters = len([lbl for lbl in unique_labels if lbl != -1])
    n_noise = int((labels == -1).sum())
    clustered_count = int((labels != -1).sum())

    cluster_sizes = (
        pd.Series(labels[labels != -1]).value_counts() if clustered_count > 0 else pd.Series(dtype=int)
    )

    sil_score = None
    non_noise_mask = labels != -1
    if n_clusters >= 2 and non_noise_mask.sum() > n_clusters:
        eval_idx = np.where(non_noise_mask)[0]
        if len(eval_idx) > 5000:
            rng = np.random.default_rng(random_state)
            eval_idx = rng.choice(eval_idx, size=5000, replace=False)
        sil_score = round(
            float(silhouette_score(coords_rad[eval_idx], labels[eval_idx], metric="haversine")),
            4,
        )

    stats = {
        "algorithm": "DBSCAN (Haversine)",
        "total_points": len(valid_df),
        "eps_km": eps_km,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "n_noise_points": n_noise,
        "noise_pct": round(n_noise / max(len(valid_df), 1) * 100, 2),
        "clustered_points": clustered_count,
        "largest_cluster_size": int(cluster_sizes.max()) if not cluster_sizes.empty else 0,
        "avg_cluster_size": round(float(cluster_sizes.mean()), 1) if not cluster_sizes.empty else 0.0,
        "silhouette_score": sil_score,
    }
    return valid_df, stats


def run_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 15,
    sample_size: int = DEFAULT_CLUSTERING_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict]:
    """
    Run K-Means clustering on accident coordinates as a comparative baseline.
    """
    valid_df = filter_valid_coordinates(df)
    if len(valid_df) > sample_size:
        valid_df = valid_df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    n_clusters = min(n_clusters, max(2, len(valid_df) - 1))
    coords = valid_df[["Start_Lat", "Start_Lng"]].to_numpy(dtype="float64")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(coords)
    valid_df["KMeans_Cluster"] = labels

    cluster_sizes = pd.Series(labels).value_counts()

    sil_score = None
    if n_clusters >= 2 and len(valid_df) > n_clusters:
        eval_n = min(5000, len(coords))
        rng = np.random.default_rng(random_state)
        eval_idx = rng.choice(len(coords), size=eval_n, replace=False)
        sil_score = round(float(silhouette_score(coords[eval_idx], labels[eval_idx])), 4)

    centroids_df = pd.DataFrame(
        {
            "Cluster_ID": range(n_clusters),
            "Center_Lat": model.cluster_centers_[:, 0],
            "Center_Lng": model.cluster_centers_[:, 1],
            "Accident_Count": [int(cluster_sizes.get(i, 0)) for i in range(n_clusters)],
        }
    ).sort_values("Accident_Count", ascending=False).reset_index(drop=True)

    stats = {
        "algorithm": "K-Means",
        "total_points": len(valid_df),
        "n_clusters": n_clusters,
        "n_noise_points": 0,
        "noise_pct": 0.0,
        "clustered_points": len(valid_df),
        "largest_cluster_size": int(cluster_sizes.max()),
        "avg_cluster_size": round(float(cluster_sizes.mean()), 1),
        "inertia": round(float(model.inertia_), 2),
        "silhouette_score": sil_score,
        "centroids": centroids_df,
    }
    return valid_df, stats


def compare_clustering_methods(dbscan_stats: dict, kmeans_stats: dict) -> pd.DataFrame:
    """Return a side-by-side comparison DataFrame between DBSCAN and K-Means."""
    rows = [
        {
            "Metric": "Algorithm",
            "DBSCAN": dbscan_stats.get("algorithm", "DBSCAN"),
            "K-Means": kmeans_stats.get("algorithm", "K-Means"),
        },
        {
            "Metric": "Points Analyzed",
            "DBSCAN": dbscan_stats.get("total_points", 0),
            "K-Means": kmeans_stats.get("total_points", 0),
        },
        {
            "Metric": "Clusters Identified",
            "DBSCAN": dbscan_stats.get("n_clusters", 0),
            "K-Means": kmeans_stats.get("n_clusters", 0),
        },
        {
            "Metric": "Noise / Outlier Points",
            "DBSCAN": f"{dbscan_stats.get('n_noise_points', 0):,} ({dbscan_stats.get('noise_pct', 0)}%)",
            "K-Means": "0 (forces all points into clusters)",
        },
        {
            "Metric": "Largest Cluster Size",
            "DBSCAN": dbscan_stats.get("largest_cluster_size", 0),
            "K-Means": kmeans_stats.get("largest_cluster_size", 0),
        },
        {
            "Metric": "Average Cluster Size",
            "DBSCAN": dbscan_stats.get("avg_cluster_size", 0.0),
            "K-Means": kmeans_stats.get("avg_cluster_size", 0.0),
        },
        {
            "Metric": "Silhouette Score",
            "DBSCAN": dbscan_stats.get("silhouette_score", "N/A"),
            "K-Means": kmeans_stats.get("silhouette_score", "N/A"),
        },
    ]
    return pd.DataFrame(rows)
