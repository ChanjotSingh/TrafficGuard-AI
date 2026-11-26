"""Page 6 — Interactive Accident Map (Anshdeep Singh)."""

import streamlit as st
from streamlit_folium import st_folium

from src.geospatial.clustering import run_dbscan, run_kmeans
from src.geospatial.hotspot_analysis import rank_hotspots
from src.geospatial.mapping import build_interactive_map
from src.visualization.dashboard import (
    get_cached_working_data,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Interactive Accident & Hotspot Map",
    "Explore actual accident coordinates, density heatmaps, DBSCAN hotspots, and K-Means centers",
    owner="Anshdeep Singh",
)

_, feat_df, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

st.sidebar.subheader("Map Filters & Layers")
states = ["All States"] + sorted(feat_df["State"].dropna().unique().tolist())
chosen_state = st.sidebar.selectbox("State", states)
sev_filter = st.sidebar.multiselect("Severity", [1, 2, 3, 4], default=[1, 2, 3, 4])

map_df = feat_df.copy()
if chosen_state != "All States":
    map_df = map_df[map_df["State"] == chosen_state]
if sev_filter:
    map_df = map_df[map_df["Severity"].isin(sev_filter)]

max_markers = st.sidebar.slider("Max Map Markers", min_value=500, max_value=5000, value=2000, step=500)
show_markers = st.sidebar.checkbox("Show Accident Markers", value=True)
show_heatmap = st.sidebar.checkbox("Show Density Heatmap", value=True)
show_dbscan = st.sidebar.checkbox("Show DBSCAN Hotspots", value=True)
show_kmeans = st.sidebar.checkbox("Show K-Means Centers", value=False)

hotspots_df = None
kmeans_centroids = None

if show_dbscan and len(map_df) >= 25:
    db_df, _ = run_dbscan(map_df, eps_km=5.0, min_samples=15, sample_size=15_000)
    hotspots_df = rank_hotspots(db_df, cluster_col="DBSCAN_Cluster", top_n=20)

if show_kmeans and len(map_df) >= 15:
    _, km_stats = run_kmeans(map_df, n_clusters=10, sample_size=15_000)
    kmeans_centroids = km_stats.get("centroids")

st.caption(
    f"Filtered records: **{len(map_df):,}** | Rendering up to **{min(len(map_df), max_markers):,}** markers with OpenStreetMap & CartoDB Dark Matter layers."
)

folium_map = build_interactive_map(
    df=map_df,
    hotspots_df=hotspots_df,
    kmeans_centroids=kmeans_centroids,
    show_markers=show_markers,
    show_heatmap=show_heatmap,
    show_dbscan=show_dbscan,
    show_kmeans=show_kmeans,
    max_markers=max_markers,
)
st_folium(folium_map, width=None, height=620, returned_objects=[])

if hotspots_df is not None and not hotspots_df.empty:
    with st.expander("View Top Plotted DBSCAN Hotspots"):
        st.dataframe(hotspots_df, use_container_width=True, hide_index=True)
