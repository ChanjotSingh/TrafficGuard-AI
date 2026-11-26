"""
Prepare TrafficGuard AI persisted assets from the actual local dataset:
1. Full dataset profile JSON (data/processed/dataset_profile.json)
2. Deployment-ready stratified sample (data/processed/deployment_sample.csv.gz)
3. Train and save all 4 supervised ML models (models/saved_models/ & models/metadata/)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORE_COLUMNS, DEPLOYMENT_SAMPLE_PATH, PROCESSED_DATA_DIR
from src.data.loader import get_dataset_profile, load_dataset
from src.models.train import train_all_models


def main() -> None:
    print("[1/3] Computing full-dataset profile from raw CSV...")
    profile = get_dataset_profile(compute_if_missing=True)
    print(f"      Full dataset rows: {profile['total_rows']:,} | Columns: {profile['total_columns']}")

    print("[2/3] Generating GitHub/Cloud-ready stratified deployment sample (60,000 rows)...")
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    deploy_df, _ = load_dataset(sample_size=60_000, stratified=True, usecols=CORE_COLUMNS)
    deploy_df.to_csv(DEPLOYMENT_SAMPLE_PATH, index=False, compression="gzip")
    size_mb = DEPLOYMENT_SAMPLE_PATH.stat().st_size / (1024 * 1024)
    print(f"      Saved {DEPLOYMENT_SAMPLE_PATH.name} ({size_mb:.2f} MB)")

    print("[3/3] Training all 4 ML models on 100,000 stratified records...")
    eval_summary = train_all_models(
        sample_size=100_000,
        run_cv=True,
        progress_callback=lambda msg, pct: print(f"      [{int(pct*100):3d}%] {msg}"),
    )
    print(f"\nBest Model Selected: {eval_summary['best_model']}")
    for m in eval_summary["models"]:
        print(
            f"  - {m['model_name']:<20} | Acc: {m['accuracy']:.4f} | "
            f"F1_Macro: {m['f1_macro']:.4f} | F1_Weighted: {m['f1_weighted']:.4f} | "
            f"CV_F1_Macro: {m['cv_f1_macro']}"
        )


if __name__ == "__main__":
    main()
