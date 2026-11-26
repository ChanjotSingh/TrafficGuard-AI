"""
Interactive Folium map builder for TrafficGuard AI (Anshdeep Singh).
Supports OpenStreetMap & CartoDB Dark Matter tiles, MarkerCluster, HeatMap,
DBSCAN hotspot overlays, K-Means centroids, and LayerControl.
"""

from __future__ import annotations

import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd

from src.config import MAX_INTERACTIVE_MAP_POINTS, SEVERITY_COLORS


CLUSTER_PALETTE = [
    "#38BDF8", "#F472B6", "#A78BFA", "#34D399", "#FBBF24",
    "#FB7185", "#60A5FA", "#2DD4BF", "#F97316", "#C084FC",
]


def build_interactive_map(
    df: pd.DataFrame,
    hotspots_df: pd.DataFrame | None = None,
    kmeans_centroids: pd.DataFrame | None = None,
    show_markers: bool = True,
    show_heatmap: bool = True,
    show_dbscan: bool = True,
    show_kmeans: bool = False,
    max_markers: int = MAX_INTERACTIVE_MAP_POINTS,
) -> folium.Map:
    """
    Build an interactive Folium map using actual dataset coordinates.
    """
    valid = df.dropna(subset=["Start_Lat", "Start_Lng"]).copy()
    if valid.empty:
        return folium.Map(location=[39.8283, -98.5795], zoom_start=4, tiles="CartoDB dark_matter")

    center_lat = float(valid["Start_Lat"].mean())
    center_lng = float(valid["Start_Lng"].mean())

    m = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=4,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Sample for browser responsiveness if needed
    plot_df = (
        valid.sample(n=max_markers, random_state=42)
        if len(valid) > max_markers
        else valid
    )

    # 1. Accident Density Heatmap
    if show_heatmap:
        heat_data = plot_df[["Start_Lat", "Start_Lng"]].values.tolist()
        heat_layer = folium.FeatureGroup(name="Accident Density Heatmap", show=True)
        HeatMap(heat_data, radius=14, blur=18, max_zoom=13).add_to(heat_layer)
        heat_layer.add_to(m)

    # 2. Accident Location Markers with MarkerCluster
    if show_markers:
        marker_group = folium.FeatureGroup(name="Accident Markers (Clustered)", show=True)
        mc = MarkerCluster().add_to(marker_group)
        for row in plot_df.itertuples(index=False):
            sev = int(getattr(row, "Severity", 2))
            color = SEVERITY_COLORS.get(sev, "#38BDF8")
            city = getattr(row, "City", "N/A")
            state = getattr(row, "State", "N/A")
            weather = getattr(row, "Weather_Condition", "N/A")
            start_time = getattr(row, "Start_Time", "N/A")
            popup_html = (
                f"<div style='font-family:sans-serif;font-size:12px;min-width:180px;'>"
                f"<b>Severity {sev}</b><br>"
                f"<b>Location:</b> {city}, {state}<br>"
                f"<b>Weather:</b> {weather}<br>"
                f"<b>Time:</b> {start_time}<br>"
                f"<b>Coords:</b> {row.Start_Lat:.4f}, {row.Start_Lng:.4f}"
                f"</div>"
            )
            folium.CircleMarker(
                location=[float(row.Start_Lat), float(row.Start_Lng)],
                radius=5,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=260),
            ).add_to(mc)
        marker_group.add_to(m)

    # 3. DBSCAN Hotspot Zones
    if show_dbscan and hotspots_df is not None and not hotspots_df.empty:
        dbscan_group = folium.FeatureGroup(name="DBSCAN Top Hotspots", show=True)
        max_count = max(float(hotspots_df["Accident_Count"].max()), 1.0)
        for idx, row in hotspots_df.iterrows():
            color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
            radius_m = 4000 + (float(row["Accident_Count"]) / max_count) * 22000
            popup_html = (
                f"<div style='font-family:sans-serif;font-size:12px;min-width:200px;'>"
                f"<b>Hotspot Rank #{int(row['Rank'])} (Cluster {int(row['Cluster_ID'])})</b><br>"
                f"<b>Area:</b> {row['City']}, {row['State']}<br>"
                f"<b>Accidents:</b> {int(row['Accident_Count']):,}<br>"
                f"<b>Avg Severity:</b> {row['Avg_Severity']}<br>"
                f"<b>High-Severity (3-4):</b> {int(row['High_Severity_Count']):,}<br>"
                f"<b>Density:</b> {row['Density_per_km2']} / km²"
                f"</div>"
            )
            folium.Circle(
                location=[float(row["Center_Lat"]), float(row["Center_Lng"])],
                radius=radius_m,
                color=color,
                weight=2,
                fill=True,
                fill_color=color,
                fill_opacity=0.28,
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"#{int(row['Rank'])} {row['City']}, {row['State']} ({int(row['Accident_Count'])} accidents)",
            ).add_to(dbscan_group)
        dbscan_group.add_to(m)

    # 4. K-Means Cluster Centroids
    if show_kmeans and kmeans_centroids is not None and not kmeans_centroids.empty:
        km_group = folium.FeatureGroup(name="K-Means Cluster Centers", show=True)
        for idx, row in kmeans_centroids.iterrows():
            folium.Marker(
                location=[float(row["Center_Lat"]), float(row["Center_Lng"])],
                icon=folium.Icon(color="purple", icon="info-sign"),
                popup=(
                    f"<b>K-Means Cluster {int(row['Cluster_ID'])}</b><br>"
                    f"Accidents: {int(row['Accident_Count']):,}"
                ),
                tooltip=f"K-Means Cluster {int(row['Cluster_ID'])} ({int(row['Accident_Count']):,})",
            ).add_to(km_group)
        km_group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m
