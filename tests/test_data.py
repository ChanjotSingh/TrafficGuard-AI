"""Unit tests for dataset loading and validation (Ramneet Singh)."""

from src.config import DEPLOYMENT_SAMPLE_PATH
from src.data.loader import load_dataset, standardize_columns
from src.data.validator import validate_dataset


def test_load_sample_and_validate():
    df, meta = load_dataset(sample_size=2000, stratified=True, path=DEPLOYMENT_SAMPLE_PATH)
    assert 1990 <= len(df) <= 2000
    assert meta["loaded_rows"] == len(df)
    report = validate_dataset(df)
    assert report["is_valid"] is True
    assert "Severity" in df.columns
    assert "Start_Lat" in df.columns
    assert "Start_Lng" in df.columns


def test_column_compatibility_layer():
    import pandas as pd

    alt_df = pd.DataFrame(
        {
            "severity": [2],
            "start_time": ["2022-05-01 08:30:00"],
            "Latitude": [34.05],
            "Longitude": [-118.24],
        }
    )
    std = standardize_columns(alt_df)
    assert set(["Severity", "Start_Time", "Start_Lat", "Start_Lng"]).issubset(std.columns)
