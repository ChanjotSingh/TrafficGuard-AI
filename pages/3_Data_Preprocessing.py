"""Page 3 — Data Preprocessing & Feature Engineering (Ramneet Singh)."""

import pandas as pd
import streamlit as st

from src.data.feature_engineering import engineer_features
from src.data.preprocessing import preprocess_data
from src.reports.report_generator import generate_analytical_csv
from src.visualization.dashboard import (
    get_cached_working_data,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Data Preprocessing & Feature Engineering",
    "Missing-value treatment, duplicate removal, outlier clipping, and temporal/road feature creation",
    owner="Ramneet Singh",
)

raw_df, _, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

st.sidebar.subheader("Preprocessing Controls")
drop_high_missing = st.sidebar.checkbox("Drop high-missingness columns", value=True)
impute_missing = st.sidebar.checkbox("Impute remaining missing values", value=True)
remove_dups = st.sidebar.checkbox("Remove duplicate rows/IDs", value=True)
clip_outliers = st.sidebar.checkbox("Clip physical weather outliers", value=True)

clean_df, report = preprocess_data(
    raw_df,
    drop_high_missing=drop_high_missing,
    impute_missing=impute_missing,
    remove_duplicates=remove_dups,
    clip_outliers=clip_outliers,
)
engineered_df = engineer_features(clean_df)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Rows Before → After", f"{report['initial_rows']:,} → {report['final_rows']:,}", f"Removed: {report['rows_removed']:,}")
with c2:
    render_kpi_card("Missing Cells", f"{report['initial_missing_cells']:,} → {report['final_missing_cells']:,}", "After imputation")
with c3:
    render_kpi_card("Duplicates Removed", f"{report['duplicates_removed']:,}", f"Invalid coords: {report['invalid_coords_removed']:,}")
with c4:
    render_kpi_card("Engineered Columns", f"{engineered_df.shape[1]}", f"Started with {report['initial_cols']} columns")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Before vs After Comparison")
    comp_df = pd.DataFrame(
        {
            "Metric": ["Row Count", "Column Count", "Missing Cells"],
            "Before": [report["initial_rows"], report["initial_cols"], report["initial_missing_cells"]],
            "After Cleaning": [report["final_rows"], report["final_cols"], report["final_missing_cells"]],
            "After Feature Eng.": [len(engineered_df), engineered_df.shape[1], int(engineered_df.isna().sum().sum())],
        }
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    if report["outliers_clipped"]:
        st.subheader("Outliers Clipped")
        st.json(report["outliers_clipped"])

with col_b:
    st.subheader("Imputation & Dropped Columns")
    st.write("**Dropped High-Missingness Columns:**", report["dropped_columns"] or "None")
    if report["imputed_summary"]:
        imp_df = pd.DataFrame(
            [{"Column": k, "Strategy": v} for k, v in report["imputed_summary"].items()]
        )
        st.dataframe(imp_df, use_container_width=True, hide_index=True)

st.subheader("Engineered Features Preview")
new_cols = [c for c in ["Hour", "DayName", "Month", "Year", "IsWeekend", "IsRushHour", "DayNight", "Weather_Category", "Road_Feature_Count", "Risk_Level"] if c in engineered_df.columns]
st.dataframe(engineered_df[new_cols + ["Severity", "State", "City"]].head(100), use_container_width=True)

st.download_button(
    label="Download Cleaned & Engineered Dataset (CSV)",
    data=generate_analytical_csv(engineered_df.head(50_000)),
    file_name="trafficguard_cleaned_engineered.csv",
    mime="text/csv",
)
