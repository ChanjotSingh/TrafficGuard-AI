"""Page 1 — Home / Executive Dashboard (Simarjeet Singh)."""

import pandas as pd
import streamlit as st

from src.analysis.eda import accidents_by_hour, compute_eda_summary, state_distribution
from src.geospatial.clustering import run_dbscan
from src.geospatial.hotspot_analysis import rank_hotspots
from src.models.model_utils import load_evaluation_summary
from src.visualization.charts import (
    plot_hourly_trend,
    plot_severity_distribution,
)
from src.visualization.dashboard import (
    get_cached_profile,
    get_cached_working_data,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "TrafficGuard AI — Executive Dashboard",
    "Intelligent Traffic Accident Risk Prediction and Hotspot Analysis Using Machine Learning",
    owner="Simarjeet Singh (Integration & Dashboard)",
)

_, feat_df, meta, _ = get_cached_working_data()
profile = get_cached_profile()
render_sidebar_status(meta)

eda_summary = compute_eda_summary(feat_df)
eval_summary = load_evaluation_summary()

# Compute quick cached hotspot count
@st.cache_data(show_spinner=False)
def _quick_hotspots(_df: pd.DataFrame):
    clustered, stats = run_dbscan(_df, eps_km=5.0, min_samples=25, sample_size=25_000)
    ranked = rank_hotspots(clustered, top_n=15)
    return stats, ranked

db_stats, top_hotspots = _quick_hotspots(feat_df)

# Top KPI row
c1, c2, c3, c4 = st.columns(4)
with c1:
    full_total = profile.get("total_rows", eda_summary["total_records"]) if profile else eda_summary["total_records"]
    render_kpi_card(
        "Total Dataset Records",
        f"{full_total:,}",
        f"Active working sample: {eda_summary['total_records']:,}",
    )
with c2:
    render_kpi_card(
        "DBSCAN Hotspots Detected",
        f"{db_stats['n_clusters']:,}",
        f"eps=5 km | min_samples=25",
    )
with c3:
    render_kpi_card(
        "Average Severity",
        f"{eda_summary['avg_severity']}",
        f"Across {eda_summary['unique_states']} US states",
    )
with c4:
    if eval_summary and eval_summary.get("models"):
        best = eval_summary["best_model"]
        best_row = next(m for m in eval_summary["models"] if m["model_name"] == best)
        render_kpi_card(
            "Best ML Model",
            best,
            f"Macro F1: {best_row['f1_macro']:.4f} | Acc: {best_row['accuracy']:.4f}",
        )
    else:
        render_kpi_card("Best ML Model", "Not Trained", "Go to Model Comparison to train")

# Charts row
col_l, col_r = st.columns(2)
with col_l:
    st.plotly_chart(
        plot_severity_distribution(eda_summary["severity_counts"]),
        use_container_width=True,
    )
with col_r:
    hourly_df = accidents_by_hour(feat_df)
    st.plotly_chart(plot_hourly_trend(hourly_df), use_container_width=True)

# Geographic overview & Navigation shortcuts
col_geo, col_nav = st.columns([3, 2])
with col_geo:
    st.subheader("Top Accident States & Hotspots")
    st_df = state_distribution(feat_df, top_n=10)
    st.dataframe(st_df, use_container_width=True, hide_index=True)

with col_nav:
    st.subheader("Quick Navigation")
    st.page_link("pages/4_Exploratory_Analysis.py", label="Explore Temporal & Weather EDA", icon="📈")
    st.page_link("pages/5_Hotspot_Analysis.py", label="Run DBSCAN & K-Means Clustering", icon="📍")
    st.page_link("pages/6_Interactive_Map.py", label="Open Interactive Folium Map", icon="🗺️")
    st.page_link("pages/7_Risk_Prediction.py", label="Predict Accident Severity Risk", icon="🎯")
    st.page_link("pages/8_Model_Comparison.py", label="Compare 4 ML Classifiers", icon="🤖")
    st.page_link("pages/9_Reports.py", label="Download PDF & CSV Reports", icon="📄")
