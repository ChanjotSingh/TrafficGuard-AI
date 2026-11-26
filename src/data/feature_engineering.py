"""
Feature engineering module (Ramneet Singh).
Extracts temporal, weather, road-infrastructure, and transparent risk-level features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RISK_TO_INT, SEVERITY_TO_RISK

ROAD_BOOL_FEATURES = [
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
    "Turning_Loop",
]


def categorize_weather(condition: str) -> str:
    """Group granular weather condition strings into clean analytical categories."""
    if not isinstance(condition, str) or not condition.strip():
        return "Unknown"
    c = condition.lower()
    if any(k in c for k in ["thunder", "t-storm", "storm", "tornado", "squall"]):
        return "Thunderstorm"
    if any(k in c for k in ["snow", "sleet", "ice", "hail", "blizzard", "wintry", "freezing"]):
        return "Snow/Ice"
    if any(k in c for k in ["rain", "drizzle", "shower"]):
        return "Rain"
    if any(k in c for k in ["fog", "mist", "haze", "smoke", "dust", "ash"]):
        return "Fog/Haze"
    if any(k in c for k in ["cloud", "overcast"]):
        return "Cloudy"
    if any(k in c for k in ["wind", "breez"]):
        return "Windy"
    if any(k in c for k in ["clear", "fair", "sunny"]):
        return "Clear"
    return "Other"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create temporal, weather, road-infrastructure, and Risk_Level features.
    Safe to run on both full/sampled datasets and single-row prediction inputs.
    """
    out = df.copy()

    # Temporal features from Start_Time
    if "Start_Time" in out.columns:
        dt = pd.to_datetime(out["Start_Time"], format="mixed", errors="coerce")
        out["Hour"] = dt.dt.hour.fillna(12).astype("int8")
        out["DayOfWeek"] = dt.dt.dayofweek.fillna(0).astype("int8")
        out["DayName"] = dt.dt.day_name().fillna("Monday")
        out["Month"] = dt.dt.month.fillna(1).astype("int8")
        out["Year"] = dt.dt.year.fillna(2022).astype("int16")
        out["IsWeekend"] = out["DayOfWeek"].isin([5, 6]).astype("int8")
        # Morning rush (7-9) and evening rush (16-19)
        out["IsRushHour"] = (
            out["Hour"].isin([7, 8, 9, 16, 17, 18, 19])
        ).astype("int8")

    # Day / Night classification
    if "Sunrise_Sunset" in out.columns:
        out["DayNight"] = out["Sunrise_Sunset"].fillna("Day").astype(str)
    elif "Hour" in out.columns:
        out["DayNight"] = np.where((out["Hour"] >= 6) & (out["Hour"] < 19), "Day", "Night")

    # Weather category
    if "Weather_Condition" in out.columns:
        out["Weather_Category"] = out["Weather_Condition"].astype(str).map(categorize_weather)

    # Road infrastructure count
    present_road_cols = [c for c in ROAD_BOOL_FEATURES if c in out.columns]
    if present_road_cols:
        road_matrix = out[present_road_cols].astype("int8")
        out["Road_Feature_Count"] = road_matrix.sum(axis=1).astype("int8")
        out["Has_Road_Control"] = (out["Road_Feature_Count"] > 0).astype("int8")

    # Transparent Risk_Level derived from actual Severity (1-4)
    if "Severity" in out.columns:
        out["Risk_Level"] = out["Severity"].map(SEVERITY_TO_RISK).fillna("Low")
        out["Risk_Code"] = out["Risk_Level"].map(RISK_TO_INT).fillna(0).astype("int8")

    return out
