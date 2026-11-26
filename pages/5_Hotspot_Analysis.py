"""Page 5 — Accident Hotspot Analysis (Anshdeep Singh)."""

import plotly.express as px
import streamlit as st

from src.geospatial.clustering import (
    compare_clustering_methods,
    run_dbscan,
    run_kmeans,
)
from src.geospatial.hotspot_analysis import rank_hotspots
from src.visualization.charts import apply_dark_theme
from src.visualization.dashboard import (
    get_cached_working_data,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Accident Hotspot Analysis",
    "Density-based spatial clustering (DBSCAN with Haversine distance) vs K-Means clustering",
    owner="Anshdeep Singh",
)

_, feat_df, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

st.sidebar.subheader("Clustering Parameters")
states = ["All States"] + sorted(feat_df["State"].dropna().unique().tolist())
chosen_state = st.sidebar.selectbox("Geographic Scope", states)
scope_df = feat_df if chosen_state == "All States" else feat_df[feat_df["State"] == chosen_state]

sample_n = st.sidebar.slider("Clustering Sample Size", min_value=2_000, max_value=50_000, value=25_000, step=2_500)
eps_km = st.sidebar.slider("DBSCAN Epsilon (km)", min_value=1.0, max_value=25.0, value=5.0, step=0.5)
min_samples = st.sidebar.slider("DBSCAN Min Samples", min_value=5, max_value=100, value=25, step=5)
kmeans_k = st.sidebar.slider("K-Means Clusters (k)", min_value=3, max_value=40, value=15, step=1)

with st.spinner("Running DBSCAN (Haversine) and K-Means clustering..."):
    db_df, db_stats = run_dbscan(scope_df, eps_km=eps_km, min_samples=min_samples, sample_size=sample_n)
    km_df, km_stats = run_kmeans(scope_df, n_clusters=kmeans_k, sample_size=sample_n)
    hotspots = rank_hotspots(db_df, cluster_col="DBSCAN_Cluster", top_n=25)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("DBSCAN Clusters", f"{db_stats['n_clusters']}", f"eps={eps_km} km, min_samples={min_samples}")
with c2:
    render_kpi_card("DBSCAN Noise Points", f"{db_stats['n_noise_points']:,}", f"{db_stats['noise_pct']}% sparse points")
with c3:
    render_kpi_card("K-Means Clusters", f"{km_stats['n_clusters']}", f"Silhouette: {km_stats['silhouette_score']}")
with c4:
    top_city = f"{hotspots.iloc[0]['City']}, {hotspots.iloc[0]['State']}" if not hotspots.empty else "N/A"
    render_kpi_card("#1 Ranked Hotspot", top_city, f"{int(hotspots.iloc[0]['Accident_Count']):,} accidents" if not hotspots.empty else "")

st.info(
    "Note: DBSCAN identifies high-density spatial concentrations using Haversine distance on radian-converted "
    "coordinates. Clustering outputs represent spatial density patterns rather than formal Getis-Ord Gi* statistical significance tests."
)

tab1, tab2, tab3 = st.tabs(["Ranked Hotspots", "DBSCAN vs K-Means Comparison", "Spatial Scatter View"])
with tab1:
    if not hotspots.empty:
        st.dataframe(hotspots, use_container_width=True, hide_index=True)
    else:
        st.warning("No dense DBSCAN clusters found with the current parameters. Try increasing Epsilon (km) or lowering Min Samples.")

with tab2:
    comp_df = compare_clustering_methods(db_stats, km_stats)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.subheader("K-Means Cluster Sizes")
    st.dataframe(km_stats["centroids"], use_container_width=True, hide_index=True)

with tab3:
    col_l, col_r = st.columns(2)
    with col_l:
        plot_db = db_df[db_df["DBSCAN_Cluster"] != -1].head(8000)
        fig_db = px.scatter(
            plot_db,
            x="Start_Lng",
            y="Start_Lat",
            color=plot_db["DBSCAN_Cluster"].astype(str),
            hover_data=["City", "State", "Severity"],
        )
        fig_db.update_layout(showlegend=False)
        st.plotly_chart(apply_dark_theme(fig_db, "DBSCAN Clusters (Excluding Noise)"), use_container_width=True)
    with col_r:
        plot_km = km_df.head(8000)
        fig_km = px.scatter(
            plot_km,
            x="Start_Lng",
            y="Start_Lat",
            color=plot_km["KMeans_Cluster"].astype(str),
            hover_data=["City", "State", "Severity"],
        )
        fig_km.update_layout(showlegend=False)
        st.plotly_chart(apply_dark_theme(fig_km, f"K-Means Clusters (k={kmeans_k})"), use_container_width=True)
