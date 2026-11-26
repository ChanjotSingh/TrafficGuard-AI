"""
TrafficGuard AI — Intelligent Traffic Accident Risk Prediction and Hotspot Analysis.
Main Streamlit entry point (Simarjeet Singh).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path for all pages
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="TrafficGuard AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/1_Dashboard.py", title="1. Executive Dashboard", icon="📊", default=True),
    st.Page("pages/2_Dataset_Explorer.py", title="2. Dataset Explorer", icon="🗂️"),
    st.Page("pages/3_Data_Preprocessing.py", title="3. Data Preprocessing", icon="🧹"),
    st.Page("pages/4_Exploratory_Analysis.py", title="4. Exploratory Analysis", icon="📈"),
    st.Page("pages/5_Hotspot_Analysis.py", title="5. Hotspot Analysis", icon="📍"),
    st.Page("pages/6_Interactive_Map.py", title="6. Interactive Map", icon="🗺️"),
    st.Page("pages/7_Risk_Prediction.py", title="7. Risk Prediction", icon="🎯"),
    st.Page("pages/8_Model_Comparison.py", title="8. Model Comparison", icon="🤖"),
    st.Page("pages/9_Reports.py", title="9. Reports & Insights", icon="📄"),
    st.Page("pages/10_About_Project.py", title="10. About Project & Team", icon="👥"),
]

pg = st.navigation(pages)
pg.run()
