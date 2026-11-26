"""Page 9 — Reports and Insights (Simarjeet Singh)."""

import streamlit as st

from src.analysis.eda import compute_eda_summary
from src.geospatial.clustering import run_dbscan
from src.geospatial.hotspot_analysis import rank_hotspots
from src.models.model_utils import load_evaluation_summary
from src.reports.report_generator import (
    generate_analytical_csv,
    generate_model_evaluation_csv,
    generate_pdf_summary,
)
from src.visualization.dashboard import (
    get_cached_profile,
    get_cached_working_data,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Reports & Downloadable Insights",
    "Export PDF executive summaries, ML evaluation reports, hotspot rankings, and filtered accident data",
    owner="Simarjeet Singh",
)

_, feat_df, meta, _ = get_cached_working_data()
profile = get_cached_profile()
render_sidebar_status(meta)

eda_summary = compute_eda_summary(feat_df)
eval_summary = load_evaluation_summary()

@st.cache_data(show_spinner=False)
def _compute_hotspots_for_report(_df):
    db_df, _ = run_dbscan(_df, eps_km=5.0, min_samples=25, sample_size=25_000)
    return rank_hotspots(db_df, top_n=30)

hotspots_df = _compute_hotspots_for_report(feat_df)

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Executive PDF Summary Report")
    st.write("Includes dataset overview, ML model comparison, top 10 hotspots, and team contributions.")
    pdf_bytes = generate_pdf_summary(profile, eda_summary, eval_summary, hotspots_df)
    st.download_button(
        label="Download Executive Report (PDF)",
        data=pdf_bytes,
        file_name="TrafficGuard_AI_Executive_Report.pdf",
        mime="application/pdf",
        type="primary",
    )

    st.subheader("2. Model Evaluation Report (CSV)")
    if eval_summary and eval_summary.get("models"):
        st.download_button(
            label="Download Model Metrics (CSV)",
            data=generate_model_evaluation_csv(eval_summary),
            file_name="TrafficGuard_Model_Evaluation.csv",
            mime="text/csv",
        )
    else:
        st.info("Train models on Page 8 to enable ML evaluation export.")

with col2:
    st.subheader("3. Geospatial Hotspot Ranking Report (CSV)")
    if not hotspots_df.empty:
        st.download_button(
            label="Download Top Hotspots (CSV)",
            data=generate_analytical_csv(hotspots_df),
            file_name="TrafficGuard_Hotspot_Rankings.csv",
            mime="text/csv",
        )
        st.dataframe(hotspots_df.head(10), use_container_width=True, hide_index=True)

    st.subheader("4. Filtered Accident Dataset (CSV)")
    state_opt = st.selectbox("Select State for Export", ["All"] + sorted(feat_df["State"].dropna().unique().tolist()))
    export_df = feat_df if state_opt == "All" else feat_df[feat_df["State"] == state_opt]
    st.download_button(
        label=f"Download {state_opt} Accident Sample (CSV)",
        data=generate_analytical_csv(export_df.head(50_000)),
        file_name=f"TrafficGuard_Accidents_{state_opt}.csv",
        mime="text/csv",
    )
