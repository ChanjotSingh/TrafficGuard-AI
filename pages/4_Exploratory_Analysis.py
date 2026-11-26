"""Page 4 — Exploratory Data Analysis (Ramneet Singh)."""

import plotly.express as px
import streamlit as st

from src.analysis.eda import (
    accidents_by_day,
    accidents_by_hour,
    accidents_by_month,
    accidents_by_year,
    compute_eda_summary,
    correlation_matrix,
    road_feature_analysis,
    weather_distribution,
)
from src.visualization.charts import (
    apply_dark_theme,
    plot_correlation_heatmap,
    plot_daily_trend,
    plot_hourly_trend,
    plot_monthly_trend,
    plot_severity_distribution,
    plot_weather_distribution,
    plot_yearly_trend,
)
from src.visualization.dashboard import (
    get_cached_working_data,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Exploratory Data Analysis (EDA)",
    "Temporal trends, weather impact, road-feature distributions, and feature correlations",
    owner="Ramneet Singh",
)

_, feat_df, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

# Interactive State Filter
states = ["All States"] + sorted(feat_df["State"].dropna().unique().tolist())
chosen_state = st.sidebar.selectbox("Filter EDA by State", states)
eda_df = feat_df if chosen_state == "All States" else feat_df[feat_df["State"] == chosen_state]

summary = compute_eda_summary(eda_df)
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Analyzed Records", f"{summary['total_records']:,}", chosen_state)
with c2:
    render_kpi_card("Average Severity", f"{summary['avg_severity']}", "Scale 1 (Low) to 4 (High)")
with c3:
    render_kpi_card("Unique Cities", f"{summary['unique_cities']:,}", f"{summary['unique_states']} state(s)")
with c4:
    high_cnt = summary["risk_counts"].get("High", 0) + summary["risk_counts"].get("Medium", 0)
    render_kpi_card("Medium + High Risk", f"{high_cnt:,}", "Severity 3 & 4 accidents")

tab1, tab2, tab3, tab4 = st.tabs(["Temporal Trends", "Weather & Environment", "Road & Junctions", "Correlations"])

with tab1:
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(plot_hourly_trend(accidents_by_hour(eda_df)), use_container_width=True)
    with r1c2:
        st.plotly_chart(plot_daily_trend(accidents_by_day(eda_df)), use_container_width=True)
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(plot_monthly_trend(accidents_by_month(eda_df)), use_container_width=True)
    with r2c2:
        st.plotly_chart(plot_yearly_trend(accidents_by_year(eda_df)), use_container_width=True)

with tab2:
    w1, w2 = st.columns(2)
    with w1:
        st.plotly_chart(plot_weather_distribution(weather_distribution(eda_df)), use_container_width=True)
    with w2:
        st.plotly_chart(plot_severity_distribution(summary["severity_counts"]), use_container_width=True)

    w3, w4 = st.columns(2)
    with w3:
        if "Temperature(F)" in eda_df.columns:
            fig_t = px.histogram(eda_df.sample(min(20_000, len(eda_df)), random_state=42), x="Temperature(F)", nbins=40, color="Risk_Level")
            st.plotly_chart(apply_dark_theme(fig_t, "Temperature Distribution by Risk Level"), use_container_width=True)
    with w4:
        if "Visibility(mi)" in eda_df.columns:
            fig_v = px.histogram(eda_df.sample(min(20_000, len(eda_df)), random_state=42), x="Visibility(mi)", nbins=30, color="Risk_Level")
            st.plotly_chart(apply_dark_theme(fig_v, "Visibility Distribution by Risk Level"), use_container_width=True)

with tab3:
    road_df = road_feature_analysis(eda_df)
    st.dataframe(road_df, use_container_width=True, hide_index=True)
    fig_r = px.bar(road_df, x="Feature", y="Accidents_Present", color="Avg_Severity_Present", color_continuous_scale="Teal")
    st.plotly_chart(apply_dark_theme(fig_r, "Accidents by Road & Junction Feature"), use_container_width=True)

with tab4:
    corr_df = correlation_matrix(eda_df)
    if not corr_df.empty:
        st.plotly_chart(plot_correlation_heatmap(corr_df), use_container_width=True)
