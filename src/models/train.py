"""
Supervised ML training pipeline for TrafficGuard AI (Chanjot Singh).
Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost on
the preprocessed & feature-engineered accident dataset.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import DEFAULT_ML_TRAIN_SAMPLE_SIZE, RANDOM_STATE, RISK_LABELS
from src.data.feature_engineering import engineer_features
from src.data.loader import load_dataset
from src.data.preprocessing import preprocess_data
from src.models.evaluate import evaluate_classifier, select_best_model
from src.models.feature_selection import select_ml_features
from src.models.model_utils import build_preprocessor, save_artifacts


def train_all_models(
    df: pd.DataFrame | None = None,
    sample_size: int = DEFAULT_ML_TRAIN_SAMPLE_SIZE,
    test_size: float = 0.2,
    run_cv: bool = True,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict:
    """
    Train, cross-validate, evaluate, and persist all 4 supervised models.
    Returns the complete evaluation summary dictionary.
    """
    def _notify(msg: str, pct: float) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    if df is None:
        _notify("Loading dataset sample for ML training...", 0.05)
        raw_df, _ = load_dataset(sample_size=sample_size, stratified=True)
        clean_df, _ = preprocess_data(raw_df)
        feat_df = engineer_features(clean_df)
    else:
        feat_df = df.copy()
        if "Risk_Code" not in feat_df.columns:
            feat_df = engineer_features(feat_df)
        if len(feat_df) > sample_size:
            feat_df = feat_df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    num_cols, cat_cols = select_ml_features(feat_df)
    X_raw = feat_df[num_cols + cat_cols].copy()
    # Ensure boolean columns are numeric for StandardScaler
    for col in num_cols:
        X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce").astype("float32")

    y = feat_df["Risk_Code"].to_numpy(dtype="int64")

    _notify("Splitting train/test sets (80/20 stratified)...", 0.15)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names_out = list(preprocessor.get_feature_names_out())
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    model_specs = [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=10,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            True,
        ),
    ]

    trained_models = {}
    metrics_list = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    for idx, (name, model, use_sample_weight) in enumerate(model_specs):
        pct = 0.25 + idx * 0.18
        _notify(f"Training {name}...", pct)
        t0 = time.perf_counter()

        if use_sample_weight:
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)

        train_time = time.perf_counter() - t0

        cv_score = None
        if run_cv:
            # Use up to 30,000 rows for 3-fold CV to keep runtime interactive
            cv_n = min(30_000, len(X_train))
            cv_scores = cross_val_score(
                model, X_train[:cv_n], y_train[:cv_n], cv=cv, scoring="f1_macro", n_jobs=-1
            )
            cv_score = float(np.mean(cv_scores))

        metrics = evaluate_classifier(
            model=model,
            X_test=X_test,
            y_test=y_test,
            model_name=name,
            cv_f1_macro=cv_score,
            train_time_sec=train_time,
        )
        trained_models[name] = model
        metrics_list.append(metrics)

    best_model_name = select_best_model(metrics_list)

    # Extract feature importances from tree/linear models
    feature_importances = {}
    for name, model in trained_models.items():
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            top_idx = np.argsort(imp)[::-1][:15]
            feature_importances[name] = [
                {"feature": feature_names_out[i], "importance": round(float(imp[i]), 5)}
                for i in top_idx
            ]
        elif hasattr(model, "coef_"):
            imp = np.mean(np.abs(model.coef_), axis=0)
            top_idx = np.argsort(imp)[::-1][:15]
            feature_importances[name] = [
                {"feature": feature_names_out[i], "importance": round(float(imp[i]), 5)}
                for i in top_idx
            ]

    class_dist = {
        RISK_LABELS[int(k)]: int(v)
        for k, v in pd.Series(y).value_counts().sort_index().items()
    }

    evaluation_summary = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_sample_rows": int(len(feat_df)),
        "class_distribution": class_dist,
        "selection_criterion": "0.60 * F1_Macro + 0.40 * F1_Weighted",
        "best_model": best_model_name,
        "models": metrics_list,
        "feature_importances": feature_importances,
    }

    feature_info = {
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "transformed_feature_count": len(feature_names_out),
        "risk_labels": RISK_LABELS,
    }

    _notify("Saving trained models and evaluation metadata...", 0.95)
    save_artifacts(trained_models, preprocessor, evaluation_summary, feature_info)
    _notify("Training complete!", 1.0)
    return evaluation_summary
