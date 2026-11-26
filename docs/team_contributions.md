# Team Contributions — TrafficGuard AI

**Project Title:** Intelligent Traffic Accident Risk Prediction and Hotspot Analysis Using Machine Learning  
**Program:** B.Tech Computer Science Engineering (Data Science)  
**Institution:** Guru Tegh Bahadur Institute of Technology (GTBIT), Affiliated to Guru Gobind Singh Indraprastha University (GGSIPU), New Delhi  
**Project Guides:** Prof. Deepali Virmani and Mr. Amandeep Singh  

---

## 1. Chanjot Singh — Machine Learning, Model Training & Risk Prediction
- **Owned Modules:** `src/models/feature_selection.py`, `src/models/model_utils.py`, `src/models/train.py`, `src/models/evaluate.py`, `src/models/predict.py`, `tests/test_prediction.py`.
- **Dashboard Pages:** `pages/7_Risk_Prediction.py`, `pages/8_Model_Comparison.py`.
- **Key Deliverables:**
  - Target leakage prevention and pre-accident feature selection.
  - Shared `ColumnTransformer` preprocessing pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
  - Training and 3-fold stratified cross-validation of Logistic Regression, Decision Tree, Random Forest, and XGBoost with class-imbalance handling.
  - Multi-metric evaluation (Accuracy, Macro/Weighted Precision, Recall, F1, Confusion Matrices) and composite F1-based best-model selection.
  - Joblib persistence and interactive conditional severity risk prediction interface.

## 2. Ramneet Singh — Data Preprocessing, Feature Engineering & EDA
- **Owned Modules:** `src/data/loader.py`, `src/data/validator.py`, `src/data/preprocessing.py`, `src/data/feature_engineering.py`, `src/analysis/eda.py`, `tests/test_data.py`, `tests/test_preprocessing.py`.
- **Dashboard Pages:** `pages/2_Dataset_Explorer.py`, `pages/3_Data_Preprocessing.py`, `pages/4_Exploratory_Analysis.py`.
- **Key Deliverables:**
  - Chunked memory-efficient CSV loader for the 2.85 GB (7.73M-row) dataset + column compatibility layer.
  - Automated schema validation, missing-value analysis, deduplication, and physical outlier clipping.
  - Feature engineering (hour, day of week, month, year, weekend/rush-hour flags, weather categories, road feature counts, and transparent `Risk_Level` mapping).
  - Complete EDA aggregations (temporal, weather, road infrastructure, correlation matrix).

## 3. Anshdeep Singh — Geospatial Hotspot Analysis & Interactive Mapping
- **Owned Modules:** `src/geospatial/clustering.py`, `src/geospatial/hotspot_analysis.py`, `src/geospatial/mapping.py`, `tests/test_clustering.py`.
- **Dashboard Pages:** `pages/5_Hotspot_Analysis.py`, `pages/6_Interactive_Map.py`.
- **Key Deliverables:**
  - DBSCAN spatial clustering using Haversine distance on radian-converted coordinates (`ball_tree`).
  - Comparative K-Means spatial clustering with silhouette scoring and cluster distribution analysis.
  - Hotspot ranking by accident count, average severity, bounding area ($km^2$), and spatial density ($accidents/km^2$).
  - Interactive Folium map with OpenStreetMap/CartoDB tiles, `MarkerCluster`, `HeatMap`, DBSCAN hotspot circles, K-Means centroids, and `LayerControl`.

## 4. Simarjeet Singh — Streamlit Dashboard, Integration, Reports & Deployment
- **Owned Modules:** `app.py`, `src/visualization/charts.py`, `src/visualization/dashboard.py`, `src/reports/report_generator.py`, `.streamlit/config.toml`.
- **Dashboard Pages:** `pages/1_Dashboard.py`, `pages/9_Reports.py`, `pages/10_About_Project.py` and unified navigation across all 10 pages.
- **Key Deliverables:**
  - Dark navy/charcoal Streamlit multipage architecture with shared caching and KPI cards.
  - End-to-end integration of Ramneet's, Anshdeep's, and Chanjot's modules.
  - Downloadable PDF executive reports (`fpdf2`) and CSV analytical/evaluation/hotspot exports.
  - End-to-end testing, GitHub packaging, and Streamlit Community Cloud deployment readiness.
