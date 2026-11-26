"""Unit tests for ML model persistence and prediction (Chanjot Singh)."""

from src.models.model_utils import list_available_saved_models, load_evaluation_summary
from src.models.predict import predict_risk


def test_saved_models_and_prediction():
    available = list_available_saved_models()
    assert len(available) == 4, f"Expected 4 trained models, found: {available}"

    summary = load_evaluation_summary()
    assert summary is not None
    assert summary["best_model"] in available

    sample_input = {
        "State": "CA",
        "Start_Lat": 34.0522,
        "Start_Lng": -118.2437,
        "Hour": 17,
        "DayOfWeek": 4,
        "Month": 11,
        "Weather_Condition": "Rain",
        "DayNight": "Day",
        "Temperature(F)": 62.0,
        "Humidity(%)": 75.0,
        "Visibility(mi)": 3.5,
        "Wind_Speed(mph)": 12.0,
        "Pressure(in)": 29.85,
        "Junction": True,
        "Traffic_Signal": True,
    }
    res = predict_risk(sample_input)
    assert res["predicted_risk"] in {"Low", "Medium", "High"}
    assert sum(res["probabilities"].values()) > 0.99
