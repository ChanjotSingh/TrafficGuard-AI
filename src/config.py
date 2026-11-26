"""
Shared project configuration for TrafficGuard AI.
All modules reference this file for dataset paths, column compatibility,
risk-level mappings, and UI theme constants.
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories (handle both Data/Raw and data/raw for cross-platform compatibility)
RAW_DATA_CANDIDATES = [
    PROJECT_ROOT / "Data" / "Raw" / "US_Accidents_March23.csv",
    PROJECT_ROOT / "data" / "raw" / "US_Accidents_March23.csv",
]
PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "Data" / "processed"
    if (PROJECT_ROOT / "Data" / "processed").exists()
    else PROJECT_ROOT / "data" / "processed"
)
DEPLOYMENT_SAMPLE_PATH = PROCESSED_DATA_DIR / "deployment_sample.csv.gz"
CLEANED_PARQUET_PATH = PROCESSED_DATA_DIR / "cleaned_sample.parquet"
DATASET_PROFILE_PATH = PROCESSED_DATA_DIR / "dataset_profile.json"

# Model directories
MODELS_DIR = PROJECT_ROOT / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"
MODEL_METADATA_DIR = MODELS_DIR / "metadata"

# Default working sample size for interactive local / cloud execution
DEFAULT_LOAD_SAMPLE_SIZE = 100_000
MAX_INTERACTIVE_MAP_POINTS = 5_000
DEFAULT_ML_TRAIN_SAMPLE_SIZE = 120_000
DEFAULT_CLUSTERING_SAMPLE_SIZE = 40_000
RANDOM_STATE = 42

# Column compatibility mapping (maps common alternative names -> canonical name)
COLUMN_ALIASES = {
    "Severity": ["Severity", "severity", "Accident_Severity"],
    "Start_Time": ["Start_Time", "start_time", "Timestamp", "Date_Time"],
    "End_Time": ["End_Time", "end_time"],
    "Start_Lat": ["Start_Lat", "Latitude", "lat", "latitude"],
    "Start_Lng": ["Start_Lng", "Longitude", "lng", "lon", "longitude"],
    "Temperature(F)": ["Temperature(F)", "Temperature", "Temp_F"],
    "Humidity(%)": ["Humidity(%)", "Humidity"],
    "Pressure(in)": ["Pressure(in)", "Pressure"],
    "Visibility(mi)": ["Visibility(mi)", "Visibility"],
    "Wind_Speed(mph)": ["Wind_Speed(mph)", "Wind_Speed"],
    "Precipitation(in)": ["Precipitation(in)", "Precipitation"],
    "Weather_Condition": ["Weather_Condition", "Weather", "weather_condition"],
    "State": ["State", "state"],
    "City": ["City", "city"],
    "County": ["County", "county"],
    "Street": ["Street", "street"],
    "Sunrise_Sunset": ["Sunrise_Sunset", "Day_Night", "sunrise_sunset"],
    "Junction": ["Junction", "junction"],
    "Traffic_Signal": ["Traffic_Signal", "traffic_signal"],
    "Crossing": ["Crossing", "crossing"],
    "Stop": ["Stop", "stop"],
    "Bump": ["Bump", "bump"],
    "Railway": ["Railway", "railway"],
    "Roundabout": ["Roundabout", "roundabout"],
    "Give_Way": ["Give_Way", "give_way"],
    "No_Exit": ["No_Exit", "no_exit"],
    "Traffic_Calming": ["Traffic_Calming", "traffic_calming"],
    "Amenity": ["Amenity", "amenity"],
    "Station": ["Station", "station"],
    "Turning_Loop": ["Turning_Loop", "turning_loop"],
}

# Columns needed for core analytics, geospatial, and ML (memory-efficient loading)
CORE_COLUMNS = [
    "ID",
    "Source",
    "Severity",
    "Start_Time",
    "End_Time",
    "Start_Lat",
    "Start_Lng",
    "Distance(mi)",
    "Street",
    "City",
    "County",
    "State",
    "Zipcode",
    "Timezone",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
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
    "Sunrise_Sunset",
]

# Transparent mapping from dataset Severity (1-4) to Risk Level
# Used for Risk Prediction classification (conditional severity risk given an accident)
SEVERITY_TO_RISK = {
    1: "Low",
    2: "Low",
    3: "Medium",
    4: "High",
}
RISK_LABELS = ["Low", "Medium", "High"]
RISK_TO_INT = {"Low": 0, "Medium": 1, "High": 2}
INT_TO_RISK = {0: "Low", 1: "Medium", 2: "High"}

# UI Theme Palette
THEME_COLORS = {
    "bg": "#0B1120",
    "card": "#111827",
    "border": "#1E293B",
    "primary": "#38BDF8",
    "secondary": "#818CF8",
    "high_risk": "#EF4444",
    "medium_risk": "#F59E0B",
    "low_risk": "#10B981",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}

RISK_COLORS = {
    "Low": "#10B981",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}

SEVERITY_COLORS = {
    1: "#34D399",
    2: "#38BDF8",
    3: "#F59E0B",
    4: "#EF4444",
}


def resolve_raw_dataset_path() -> Path | None:
    """Return the path to the local raw CSV if present, else None."""
    for candidate in RAW_DATA_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def resolve_active_dataset_path() -> tuple[Path, str]:
    """
    Resolve the best available dataset path.
    Returns (path, source_mode) where source_mode is 'raw_full' or 'deployment_sample'.
    """
    raw_path = resolve_raw_dataset_path()
    if raw_path is not None:
        return raw_path, "raw_full"
    if DEPLOYMENT_SAMPLE_PATH.exists():
        return DEPLOYMENT_SAMPLE_PATH, "deployment_sample"
    raise FileNotFoundError(
        "Neither Data/Raw/US_Accidents_March23.csv nor "
        "data/processed/deployment_sample.csv.gz was found."
    )
