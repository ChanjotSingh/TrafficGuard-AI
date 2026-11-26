"""
Feature selection and target leakage prevention (Chanjot Singh).
"""

from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Hour",
    "DayOfWeek",
    "Month",
    "IsWeekend",
    "IsRushHour",
    "Road_Feature_Count",
    "Junction",
    "Traffic_Signal",
    "Crossing",
    "Stop",
    "Railway",
    "Roundabout",
    "Bump",
    "Give_Way",
    "Amenity",
    "Station",
    "No_Exit",
    "Traffic_Calming",
]

CATEGORICAL_FEATURES = [
    "Weather_Category",
    "DayNight",
    "State",
]

# Excluded to prevent target leakage or post-accident information leakage
EXCLUDED_LEAKAGE_COLUMNS = [
    "ID",
    "Severity",
    "Risk_Level",
    "Risk_Code",
    "End_Time",
    "End_Lat",
    "End_Lng",
    "Distance(mi)",
    "Description",
    "Source",
]


def select_ml_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Return (numeric_cols, categorical_cols) available in df without leakage.
    """
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return num_cols, cat_cols
