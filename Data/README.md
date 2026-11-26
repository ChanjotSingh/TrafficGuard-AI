# TrafficGuard AI — Dataset Directory

## Local Full Dataset
Place the full Kaggle US Accidents dataset (`US_Accidents_March23.csv`, ~2.85 GB, 7,728,394 rows, 46 columns) inside:
- `Data/Raw/US_Accidents_March23.csv` (or `data/raw/US_Accidents_March23.csv`)

The raw CSV is excluded from Git via `.gitignore` because it exceeds GitHub's 100 MB file limit.

## Deployment Sample (`data/processed/`)
For Streamlit Community Cloud and lightweight testing, `data/processed/` contains:
- `deployment_sample.csv.gz` — A 60,000-row stratified sample generated directly from `US_Accidents_March23.csv` preserving Severity 1–4 proportions.
- `dataset_profile.json` — Exact full-dataset summary statistics computed via chunked scanning of all 7,728,394 rows.

`src/data/loader.py` automatically uses the full local CSV when present and falls back to `deployment_sample.csv.gz` in cloud deployments.
