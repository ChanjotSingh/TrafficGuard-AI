"""Page 10 — About Project and Team (Simarjeet Singh)."""

import streamlit as st

from src.visualization.dashboard import (
    get_cached_working_data,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "About TrafficGuard AI & Project Team",
    "Intelligent Traffic Accident Risk Prediction and Hotspot Analysis Using Machine Learning",
    owner="All Team Members",
)

_, _, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

st.markdown(
    """
    ### Academic Details
    - **Project Title:** Intelligent Traffic Accident Risk Prediction and Hotspot Analysis Using Machine Learning
    - **Application Name:** TrafficGuard AI
    - **Program:** B.Tech Computer Science Engineering (Data Science)
    - **Institution:** Guru Tegh Bahadur Institute of Technology (GTBIT)
    - **Affiliated University:** Guru Gobind Singh Indraprastha University (GGSIPU), New Delhi
    - **Project Guides:** Prof. Deepali Virmani and Mr. Amandeep Singh
    """
)

st.divider()
st.subheader("Four-Student Responsibility Division")

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="tg-card">
            <h4>1. Chanjot Singh</h4>
            <p><b>Role:</b> Machine Learning, Model Training & Risk Prediction</p>
            <ul>
                <li>Supervised ML pipeline (<code>src/models/</code>)</li>
                <li>Logistic Regression, Decision Tree, Random Forest & XGBoost</li>
                <li>Cross-validation, Macro/Weighted F1 evaluation & Joblib persistence</li>
                <li>Interactive conditional severity risk prediction interface</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="tg-card">
            <h4>3. Anshdeep Singh</h4>
            <p><b>Role:</b> Geospatial Hotspot Analysis & Interactive Mapping</p>
            <ul>
                <li>Geospatial clustering pipeline (<code>src/geospatial/</code>)</li>
                <li>DBSCAN (Haversine metric on radian coordinates) & K-Means baseline</li>
                <li>Hotspot density ranking & severity aggregation</li>
                <li>Interactive Folium map with MarkerCluster, HeatMap & LayerControl</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="tg-card">
            <h4>2. Ramneet Singh</h4>
            <p><b>Role:</b> Data Preprocessing, Feature Engineering & EDA</p>
            <ul>
                <li>Chunked data loader & validator (<code>src/data/</code>)</li>
                <li>Missing-value imputation, deduplication & outlier clipping</li>
                <li>Temporal, weather & road-control feature engineering</li>
                <li>Exploratory Data Analysis module (<code>src/analysis/eda.py</code>)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="tg-card">
            <h4>4. Simarjeet Singh</h4>
            <p><b>Role:</b> Streamlit Dashboard, Integration, Testing & Deployment</p>
            <ul>
                <li>Multipage Streamlit application (<code>app.py</code>, <code>pages/</code>)</li>
                <li>Dark-themed Plotly visualizations & UI components (<code>src/visualization/</code>)</li>
                <li>PDF & CSV report generation (<code>src/reports/</code>)</li>
                <li>End-to-end testing, GitHub packaging & Streamlit Cloud readiness</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.subheader("System Architecture & Scientific Integrity")
st.markdown(
    """
    - **Integrated Workflow:** `Raw Dataset` → `Ramneet (Preprocessing & EDA)` → `Anshdeep (DBSCAN/K-Means)` + `Chanjot (Supervised ML)` → `Simarjeet (Unified Streamlit App & Reports)`.
    - **Scientific Honesty:** Because the US Accidents dataset contains only historical accident records (no non-accident road-segment baselines), our supervised classifiers predict **conditional accident severity risk** (`Low`: Severity 1–2, `Medium`: Severity 3, `High`: Severity 4) given an accident occurs, rather than absolute accident-occurrence probability.
    """
)
