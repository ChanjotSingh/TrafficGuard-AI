"""
Shared Streamlit dashboard components, caching, and styling (Simarjeet Singh).
"""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_LOAD_SAMPLE_SIZE, THEME_COLORS
from src.data.feature_engineering import engineer_features
from src.data.loader import get_dataset_profile, load_dataset
from src.data.preprocessing import preprocess_data


def inject_custom_css() -> None:
    """Inject TrafficGuard AI dark navy/charcoal CSS styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME_COLORS['bg']};
            color: {THEME_COLORS['text']};
        }}
        .tg-card {{
            background: linear-gradient(145deg, #111827, #0F172A);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.75rem;
        }}
        .tg-kpi-label {{
            font-size: 0.80rem;
            color: {THEME_COLORS['muted']};
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }}
        .tg-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {THEME_COLORS['text']};
            line-height: 1.2;
        }}
        .tg-kpi-sub {{
            font-size: 0.78rem;
            color: {THEME_COLORS['primary']};
            margin-top: 0.25rem;
        }}
        .tg-badge-low {{
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid #10B981;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 600;
            display: inline-block;
        }}
        .tg-badge-medium {{
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid #F59E0B;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 600;
            display: inline-block;
        }}
        .tg-badge-high {{
            background: rgba(239, 68, 68, 0.16);
            color: #F87171;
            border: 1px solid #EF4444;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 600;
            display: inline-block;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="tg-card">
            <div class="tg-kpi-label">{label}</div>
            <div class="tg-kpi-value">{value}</div>
            <div class="tg-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, owner: str = "") -> None:
    inject_custom_css()
    st.title(f"🚦 {title}")
    if owner:
        st.caption(f"{subtitle}  •  **Module Lead:** {owner}")
    else:
        st.caption(subtitle)
    st.divider()


@st.cache_data(show_spinner="Loading TrafficGuard AI dataset...")
def get_cached_working_data(sample_size: int = DEFAULT_LOAD_SAMPLE_SIZE):
    """Load, preprocess, and feature-engineer a cached working dataset."""
    raw_df, meta = load_dataset(sample_size=sample_size, stratified=True)
    clean_df, prep_report = preprocess_data(raw_df)
    feat_df = engineer_features(clean_df)
    return raw_df, feat_df, meta, prep_report


@st.cache_data(show_spinner=False)
def get_cached_profile():
    return get_dataset_profile(compute_if_missing=True)


def render_sidebar_status(meta: dict | None = None) -> None:
    with st.sidebar:
        st.markdown("### 🚦 TrafficGuard AI")
        st.caption("Intelligent Traffic Accident Risk Prediction & Hotspot Analysis")
        if meta:
            mode_label = (
                "Full Local CSV (Chunked)"
                if meta.get("source_mode") == "raw_full"
                else "Deployment Sample"
            )
            st.info(
                f"**Source:** {mode_label}\n\n"
                f"**Active Sample:** {meta.get('loaded_rows', 0):,} rows"
            )
        st.markdown("---")
        st.caption("B.Tech CSE (Data Science) • GTBIT • GGSIPU")
