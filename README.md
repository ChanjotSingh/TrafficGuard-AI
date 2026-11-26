# TrafficGuard AI — Intelligent Traffic Accident Risk Prediction and Hotspot Analysis Using Machine Learning

**B.Tech Computer Science Engineering (Data Science) Minor Project**  
**Institution:** Guru Tegh Bahadur Institute of Technology (GTBIT), Affiliated to Guru Gobind Singh Indraprastha University (GGSIPU), New Delhi  
**Project Guides:** Prof. Deepali Virmani and Mr. Amandeep Singh

---

## Team & Responsibility Division

| Student | Responsibility | Owned Modules & Pages |
|---|---|---|
| **Chanjot Singh** | Machine Learning, Model Training & Risk Prediction | `src/models/`, Pages 7 & 8 |
| **Ramneet Singh** | Data Preprocessing, Feature Engineering & EDA | `src/data/`, `src/analysis/`, Pages 2, 3 & 4 |
| **Anshdeep Singh** | Geospatial Hotspot Analysis & Interactive Mapping | `src/geospatial/`, Pages 5 & 6 |
| **Simarjeet Singh** | Streamlit Dashboard, Integration, Reports & Deployment | `app.py`, `src/visualization/`, `src/reports/`, Pages 1, 9 & 10 |

---

## Dataset Profile
- **Source:** `US_Accidents_March23.csv` (2.85 GB, **7,728,394** rows, **46** columns)
- **Severity Distribution (Full Dataset):**
  - Severity 1: 67,366 (0.87%)
  - Severity 2: 6,156,981 (79.67%)
  - Severity 3: 1,299,337 (16.81%)
  - Severity 4: 204,710 (2.65%)
- **Deployment Strategy:** The full 2.85 GB CSV is excluded from Git via `.gitignore`. A 60,000-row stratified sample (`data/processed/deployment_sample.csv.gz`, 3.84 MB) and full-dataset profile (`data/processed/dataset_profile.json`) are included so the app runs seamlessly on Streamlit Community Cloud while retaining full local CSV processing.

---

## Observed ML Model Evaluation Results (100,000 Stratified Records, 80/20 Split)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | CV Macro F1 (3-Fold) | Selection Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Best)** | **0.6055** | **0.4472** | **0.5708** | **0.4376** | **0.6634** | 0.3763 | **0.5279** |
| Random Forest | 0.5641 | 0.4337 | 0.5520 | 0.4112 | 0.6306 | 0.4092 | 0.4989 |
| Decision Tree | 0.5020 | 0.4175 | 0.5124 | 0.3729 | 0.5832 | 0.3482 | 0.4570 |
| Logistic Regression | 0.4907 | 0.4068 | 0.5082 | 0.3622 | 0.5688 | 0.3646 | 0.4448 |

> **Scientific Validity Note:** Because the dataset contains only historical accident records (no non-accident baselines), the classifiers predict **conditional accident severity risk** (`Low` = Severity 1–2, `Medium` = Severity 3, `High` = Severity 4) given that an accident occurs, rather than absolute accident-occurrence probability.

---

## Quick Start (Local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

To regenerate the dataset profile, deployment sample, and retrain all 4 models from `Data/Raw/US_Accidents_March23.csv`:

```bash
python scripts/prepare_assets.py
```

To run the unit test suite:

```bash
python -m pytest -v
```

---

## Streamlit Community Cloud Deployment
1. Push this repository to GitHub (the `.gitignore` automatically excludes `Data/Raw/`).
2. Connect the GitHub repository in [share.streamlit.io](https://share.streamlit.io).
3. Set **Main file path** to `app.py` and deploy.
