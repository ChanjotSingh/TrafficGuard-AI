# System Architecture — TrafficGuard AI

## 1. End-to-End Integrated Pipeline

```text
Original Dataset (Data/Raw/US_Accidents_March23.csv — 7.73M rows)
       │
       ▼
[Ramneet Singh] Data Loading & Validation (src/data/loader.py, validator.py)
       │  • Chunked reading, dtype optimization, column compatibility
       ▼
[Ramneet Singh] Preprocessing & Feature Engineering (preprocessing.py, feature_engineering.py)
       │  • Deduplication, coordinate validation, imputation, outlier clipping
       │  • Temporal, weather-category, road-control & Risk_Level features
       ├───────────────────────────────┬───────────────────────────────┐
       ▼                               ▼                               ▼
[Ramneet Singh]               [Anshdeep Singh]                 [Chanjot Singh]
EDA Module                    Geospatial Module                Supervised ML Module
(src/analysis/eda.py)         (src/geospatial/)                (src/models/)
                              • DBSCAN (Haversine)             • Logistic Regression
                              • K-Means Baseline               • Decision Tree
                              • Hotspot Density Ranking        • Random Forest
                              • Folium Interactive Map         • XGBoost + Joblib
       │                               │                               │
       └───────────────────────────────┴───────────────────────────────┘
                                       │
                                       ▼
[Simarjeet Singh] Unified Streamlit Application & Reports
                  (app.py, pages/1..10, src/visualization/, src/reports/)
```

## 2. Deployment Data Strategy
- **Local Mode:** Chunked reading from `Data/Raw/US_Accidents_March23.csv` with stratified sampling and full-dataset profiling.
- **Cloud Mode (Streamlit Community Cloud):** Falls back seamlessly to `data/processed/deployment_sample.csv.gz` (60,000 stratified records) and pre-trained Joblib models in `models/saved_models/`.
