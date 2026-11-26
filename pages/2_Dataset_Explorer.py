"""Page 2 — Dataset Explorer (Ramneet Singh / Simarjeet Singh)."""

import streamlit as st

from src.data.validator import validate_dataset
from src.reports.report_generator import generate_analytical_csv
from src.visualization.dashboard import (
    get_cached_profile,
    get_cached_working_data,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Dataset Explorer",
    "Inspect schema, data types, missing values, summary statistics, and filter records",
    owner="Ramneet Singh (Data & EDA)",
)

raw_df, feat_df, meta, _ = get_cached_working_data()
profile = get_cached_profile()
render_sidebar_status(meta)

val_report = validate_dataset(raw_df)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Sample Rows", f"{val_report['rows']:,}", "Stratified working sample")
with c2:
    render_kpi_card("Columns", f"{val_report['columns']}", "Core analytics schema")
with c3:
    render_kpi_card("Missing Cells", f"{val_report['total_missing_cells']:,}", "Before preprocessing")
with c4:
    full_rows = profile.get("total_rows", val_report["rows"]) if profile else val_report["rows"]
    render_kpi_card("Full Raw CSV Rows", f"{full_rows:,}", "US_Accidents_March23.csv")

# Filters
st.subheader("Interactive Search & Filtering")
f1, f2, f3 = st.columns(3)
with f1:
    states = sorted(feat_df["State"].dropna().unique().tolist()) if "State" in feat_df.columns else []
    selected_states = st.multiselect("Filter by State", states, default=states[:3] if len(states) >= 3 else states)
with f2:
    selected_sev = st.multiselect("Filter by Severity", [1, 2, 3, 4], default=[1, 2, 3, 4])
with f3:
    search_city = st.text_input("Search City (contains)", "")

filtered = feat_df.copy()
if selected_states:
    filtered = filtered[filtered["State"].isin(selected_states)]
if selected_sev:
    filtered = filtered[filtered["Severity"].isin(selected_sev)]
if search_city.strip():
    filtered = filtered[filtered["City"].astype(str).str.contains(search_city.strip(), case=False, na=False)]

st.caption(f"Showing {len(filtered):,} matching records (previewing top 200 rows).")
st.dataframe(filtered.head(200), use_container_width=True)

st.download_button(
    label="Download Filtered Dataset (CSV)",
    data=generate_analytical_csv(filtered.head(50_000)),
    file_name="trafficguard_filtered_accidents.csv",
    mime="text/csv",
)

tab1, tab2, tab3 = st.tabs(["Missing Values & Dtypes", "Statistical Summary", "Unique Value Counts"])
with tab1:
    st.dataframe(val_report["missing_summary"], use_container_width=True, hide_index=True)
with tab2:
    st.dataframe(raw_df.describe().T, use_container_width=True)
with tab3:
    uniq_df = raw_df.nunique().reset_index()
    uniq_df.columns = ["Column", "Unique_Values"]
    st.dataframe(uniq_df.sort_values("Unique_Values", ascending=False), use_container_width=True, hide_index=True)
