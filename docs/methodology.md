# Academic Methodology & Experimental Report — TrafficGuard AI

## 1. Abstract
Road traffic accidents cause severe human and economic losses worldwide. TrafficGuard AI integrates unsupervised geospatial hotspot detection (DBSCAN with Haversine distance and K-Means clustering) with supervised machine learning severity risk classification (Logistic Regression, Decision Tree, Random Forest, and XGBoost) into a unified 10-page Streamlit decision-support platform built on the 7.73-million-record US Accidents (2016–2023) dataset.

## 2. Problem Statement & Research Gap
Traffic authorities traditionally rely on reactive, manual inspection of historical accident logs, which does not scale to state- or country-wide road networks. Prior academic work often treats spatial hotspot detection and predictive risk modeling in isolation. TrafficGuard AI bridges this gap by combining both paradigms in a single interactive dashboard.

## 3. Data Preprocessing & Feature Engineering (Ramneet Singh)
- **Chunked Loading:** `US_Accidents_March23.csv` (3,058,183,727 bytes; 7,728,394 rows; 46 columns) is profiled and sampled in 250k–500k row chunks with memory-optimized dtypes (`int8`, `float32`).
- **Cleaning:** Deduplication by `ID` and full row; coordinate bounds validation (`-90 <= Lat <= 90`, `-180 <= Lng <= 180`); high-missingness column removal (`End_Lat`, `End_Lng`, `Precipitation(in)`, `Wind_Chill(F)`); median/mode imputation; physical weather outlier clipping.
- **Feature Engineering:** `Hour`, `DayOfWeek`, `DayName`, `Month`, `Year`, `IsWeekend`, `IsRushHour`, `DayNight`, `Weather_Category`, `Road_Feature_Count`, `Has_Road_Control`, and `Risk_Level` (`Low` = Severity 1–2, `Medium` = Severity 3, `High` = Severity 4).

## 4. Geospatial Hotspot Analysis (Anshdeep Singh)
- **DBSCAN (Haversine):** Coordinates are converted to radians (`np.radians`) and clustered using `metric="haversine"` (`eps = eps_km / 6371.0088`) with `algorithm="ball_tree"`, identifying dense spatial hotspots while isolating sparse accidents as noise (`-1`).
- **K-Means Baseline:** Provides fixed-$k$ partitioning for comparative evaluation using Silhouette Score and cluster size distribution.
- **Hotspot Ranking:** Clusters are ranked by `Hotspot_Score = Accident_Count * Avg_Severity`, bounding area ($km^2$), and spatial density ($accidents/km^2$). Clustering identifies spatial density concentrations rather than formal Getis-Ord Gi* statistical significance tests.

## 5. Supervised Machine Learning & Evaluation (Chanjot Singh)
- **Leakage Prevention:** Post-accident and target columns (`ID`, `Severity`, `End_Time`, `End_Lat`, `End_Lng`, `Distance(mi)`, `Description`) are excluded.
- **Class Imbalance Handling:** Because ~80.4% of accidents are `Low` risk (Severity 1–2), ~16.9% `Medium` (Severity 3), and ~2.7% `High` (Severity 4), models use `class_weight="balanced"` (or balanced `sample_weight` for XGBoost) and are selected via `0.60 * F1_Macro + 0.40 * F1_Weighted` rather than accuracy alone.
- **Experimental Results (99,999 valid sample rows; 79,999 train / 20,000 test):**
  - **XGBoost (Selected Best Model):** Accuracy `0.6055`, Macro F1 `0.4376`, Weighted F1 `0.6634`, Selection Score `0.5279`.
  - **Random Forest:** Accuracy `0.5641`, Macro F1 `0.4112`, Weighted F1 `0.6306`, CV Macro F1 `0.4092`, Selection Score `0.4989`.
  - **Decision Tree:** Accuracy `0.5020`, Macro F1 `0.3729`, Weighted F1 `0.5832`, CV Macro F1 `0.3482`, Selection Score `0.4570`.
  - **Logistic Regression:** Accuracy `0.4907`, Macro F1 `0.3622`, Weighted F1 `0.5688`, CV Macro F1 `0.3646`, Selection Score `0.4448`.

## 6. Limitations & Future Scope
- **Accident-Only Bias:** Models predict conditional severity risk given an accident occurs, not baseline accident-occurrence probability. Incorporating non-accident traffic volume/exposure data (AADT) is a key future enhancement.
- **Future Scope:** Real-time weather API integration, spatial-temporal Graph Neural Networks, and formal Getis-Ord Gi* statistical hotspot testing.
