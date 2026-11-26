"""Unit tests for preprocessing and feature engineering (Ramneet Singh)."""

from src.config import DEPLOYMENT_SAMPLE_PATH
from src.data.feature_engineering import engineer_features
from src.data.loader import load_dataset
from src.data.preprocessing import preprocess_data


def test_preprocess_and_feature_engineering():
    raw_df, _ = load_dataset(sample_size=1500, stratified=True, path=DEPLOYMENT_SAMPLE_PATH)
    clean_df, report = preprocess_data(raw_df)
    assert report["final_rows"] > 0
    assert report["final_missing_cells"] == 0

    feat_df = engineer_features(clean_df)
    for col in ["Hour", "DayOfWeek", "Month", "IsWeekend", "IsRushHour", "Weather_Category", "Risk_Level", "Risk_Code"]:
        assert col in feat_df.columns
    assert set(feat_df["Risk_Level"].unique()).issubset({"Low", "Medium", "High"})
