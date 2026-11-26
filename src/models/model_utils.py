"""
Shared ML preprocessing pipeline and Joblib persistence utilities (Chanjot Singh).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_METADATA_DIR, SAVED_MODELS_DIR

MODEL_FILENAME_MAP = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer for numerical scaling and categorical encoding."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def save_artifacts(
    models: dict[str, Any],
    preprocessor: ColumnTransformer,
    evaluation_summary: dict,
    feature_info: dict,
) -> None:
    """Persist trained models, preprocessor, and metadata using Joblib and JSON."""
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, SAVED_MODELS_DIR / "preprocessor.joblib", compress=3)
    for name, model in models.items():
        fname = MODEL_FILENAME_MAP.get(name, f"{name.lower().replace(' ', '_')}.joblib")
        joblib.dump(model, SAVED_MODELS_DIR / fname, compress=3)

    with open(MODEL_METADATA_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    with open(MODEL_METADATA_DIR / "feature_info.json", "w", encoding="utf-8") as f:
        json.dump(feature_info, f, indent=2)


def load_evaluation_summary() -> dict | None:
    path = MODEL_METADATA_DIR / "evaluation_results.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_feature_info() -> dict | None:
    path = MODEL_METADATA_DIR / "feature_info.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_preprocessor() -> ColumnTransformer | None:
    path = SAVED_MODELS_DIR / "preprocessor.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def load_trained_model(model_name: str | None = None) -> tuple[Any, str]:
    """
    Load a specific trained model or automatically load the best model from metadata.
    Returns (model, model_name).
    """
    if model_name is None:
        summary = load_evaluation_summary()
        if summary and "best_model" in summary:
            model_name = summary["best_model"]
        else:
            model_name = "XGBoost"

    fname = MODEL_FILENAME_MAP.get(model_name, f"{model_name.lower().replace(' ', '_')}.joblib")
    path = SAVED_MODELS_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model '{model_name}' not found at {path}. Please train models first."
        )
    return joblib.load(path), model_name


def list_available_saved_models() -> list[str]:
    """Return names of all trained models currently saved on disk."""
    available = []
    for name, fname in MODEL_FILENAME_MAP.items():
        if (SAVED_MODELS_DIR / fname).exists():
            available.append(name)
    return available
