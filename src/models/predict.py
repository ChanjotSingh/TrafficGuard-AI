"""
Risk prediction interface using saved preprocessing pipeline and trained ML models (Chanjot Singh).
"""

from __future__ import annotations

import pandas as pd

from src.config import INT_TO_RISK, RISK_LABELS
from src.data.feature_engineering import categorize_weather
from src.models.model_utils import load_feature_info, load_preprocessor, load_trained_model


SCIENTIFIC_LIMITATION_NOTE = (
    "Scientific Note: This model is trained exclusively on historical accident records "
    "(US Accidents dataset). Therefore, it predicts conditional accident severity risk "
    "(Low = Severity 1-2, Medium = Severity 3, High = Severity 4) given that an accident "
    "occurs under the specified conditions — NOT the absolute probability of an accident "
    "occurring on an empty road."
)


def validate_prediction_inputs(inputs: dict) -> list[str]:
    """Validate user-supplied prediction inputs and return any error messages."""
    errors = []
    lat = float(inputs.get("Start_Lat", 0.0))
    lng = float(inputs.get("Start_Lng", 0.0))
    if not (-90.0 <= lat <= 90.0):
        errors.append("Latitude must be between -90 and 90.")
    if not (-180.0 <= lng <= 180.0):
        errors.append("Longitude must be between -180 and 180.")

    vis = float(inputs.get("Visibility(mi)", 10.0))
    if vis < 0 or vis > 50:
        errors.append("Visibility must be between 0 and 50 miles.")

    hum = float(inputs.get("Humidity(%)", 50.0))
    if hum < 0 or hum > 100:
        errors.append("Humidity must be between 0% and 100%.")
    return errors


def predict_risk(inputs: dict, model_name: str | None = None) -> dict:
    """
    Generate an actual risk prediction using the saved preprocessor and trained model.
    """
    errors = validate_prediction_inputs(inputs)
    if errors:
        raise ValueError("Invalid inputs: " + "; ".join(errors))

    preprocessor = load_preprocessor()
    feature_info = load_feature_info()
    if preprocessor is None or feature_info is None:
        raise FileNotFoundError(
            "Saved preprocessing pipeline not found. Train models first."
        )

    model, resolved_model_name = load_trained_model(model_name)

    hour = int(inputs.get("Hour", 12))
    day_of_week = int(inputs.get("DayOfWeek", 0))
    weather_raw = str(inputs.get("Weather_Condition", "Clear"))
    weather_cat = categorize_weather(weather_raw)
    day_night = str(inputs.get("DayNight", "Day" if 6 <= hour < 19 else "Night"))

    road_flags = [
        "Junction", "Traffic_Signal", "Crossing", "Stop", "Railway",
        "Roundabout", "Bump", "Give_Way", "Amenity", "Station",
        "No_Exit", "Traffic_Calming",
    ]
    road_count = sum(1 for f in road_flags if bool(inputs.get(f, False)))

    row_dict = {
        "Start_Lat": float(inputs.get("Start_Lat", 34.05)),
        "Start_Lng": float(inputs.get("Start_Lng", -118.24)),
        "Temperature(F)": float(inputs.get("Temperature(F)", 70.0)),
        "Humidity(%)": float(inputs.get("Humidity(%)", 55.0)),
        "Pressure(in)": float(inputs.get("Pressure(in)", 29.92)),
        "Visibility(mi)": float(inputs.get("Visibility(mi)", 10.0)),
        "Wind_Speed(mph)": float(inputs.get("Wind_Speed(mph)", 7.0)),
        "Hour": hour,
        "DayOfWeek": day_of_week,
        "Month": int(inputs.get("Month", 6)),
        "IsWeekend": 1 if day_of_week in (5, 6) else 0,
        "IsRushHour": 1 if hour in (7, 8, 9, 16, 17, 18, 19) else 0,
        "Road_Feature_Count": road_count,
        "Weather_Category": weather_cat,
        "DayNight": day_night,
        "State": str(inputs.get("State", "CA")),
    }
    for f in road_flags:
        row_dict[f] = 1 if bool(inputs.get(f, False)) else 0

    num_cols = feature_info["numeric_features"]
    cat_cols = feature_info["categorical_features"]
    input_df = pd.DataFrame([row_dict])[num_cols + cat_cols]

    X_transformed = preprocessor.transform(input_df)
    pred_code = int(model.predict(X_transformed)[0])
    pred_label = INT_TO_RISK.get(pred_code, "Low")

    probabilities = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_transformed)[0]
        for idx, lbl in enumerate(RISK_LABELS):
            if idx < len(probs):
                probabilities[lbl] = round(float(probs[idx]), 4)

    # Contextual explanation factors derived from actual inputs
    factors = []
    if row_dict["IsRushHour"] == 1:
        factors.append("Peak rush-hour window (high traffic interaction)")
    if row_dict["Visibility(mi)"] < 3.0:
        factors.append(f"Reduced visibility ({row_dict['Visibility(mi)']} mi)")
    if weather_cat in ("Rain", "Snow/Ice", "Thunderstorm", "Fog/Haze"):
        factors.append(f"Adverse weather condition ({weather_cat})")
    if day_night == "Night":
        factors.append("Nighttime lighting conditions")
    if road_count > 0:
        active_road = [f for f in road_flags if row_dict[f] == 1]
        factors.append(f"Road features present: {', '.join(active_road)}")
    if not factors:
        factors.append("Standard daytime / clear-weather baseline conditions")

    return {
        "model_used": resolved_model_name,
        "predicted_risk": pred_label,
        "predicted_code": pred_code,
        "probabilities": probabilities,
        "key_factors": factors,
        "limitation_note": SCIENTIFIC_LIMITATION_NOTE,
    }
