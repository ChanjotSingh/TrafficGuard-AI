"""Unit tests for DBSCAN, K-Means, and hotspot ranking (Anshdeep Singh)."""

from src.config import DEPLOYMENT_SAMPLE_PATH
from src.data.loader import load_dataset
from src.geospatial.clustering import compare_clustering_methods, run_dbscan, run_kmeans
from src.geospatial.hotspot_analysis import rank_hotspots


def test_dbscan_and_kmeans():
    df, _ = load_dataset(sample_size=3000, stratified=True, path=DEPLOYMENT_SAMPLE_PATH)
    db_df, db_stats = run_dbscan(df, eps_km=10.0, min_samples=10, sample_size=3000)
    assert "DBSCAN_Cluster" in db_df.columns
    assert db_stats["total_points"] <= 3000

    km_df, km_stats = run_kmeans(df, n_clusters=8, sample_size=3000)
    assert "KMeans_Cluster" in km_df.columns
    assert km_stats["n_clusters"] == 8

    comp = compare_clustering_methods(db_stats, km_stats)
    assert len(comp) >= 5

    hotspots = rank_hotspots(db_df, top_n=10)
    assert isinstance(hotspots.shape[0], int)
