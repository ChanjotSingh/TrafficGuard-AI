"""Page 8 — Model Training and Comparison (Chanjot Singh)."""

import pandas as pd
import streamlit as st

from src.models.model_utils import load_evaluation_summary
from src.models.train import train_all_models
from src.visualization.charts import plot_confusion_matrix, plot_model_comparison
from src.visualization.dashboard import (
    get_cached_working_data,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Model Training & Comparison",
    "Train, evaluate, and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost",
    owner="Chanjot Singh",
)

_, feat_df, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

st.sidebar.subheader("Training Configuration")
train_sample = st.sidebar.slider("Training Sample Size", 10_000, 150_000, 80_000, step=10_000)
run_cv = st.sidebar.checkbox("Run 3-Fold Cross-Validation", value=True)

if st.sidebar.button("Retrain All 4 Models", type="primary", use_container_width=True):
    prog_bar = st.progress(0.0, text="Initializing ML training pipeline...")

    def _cb(msg: str, pct: float) -> None:
        prog_bar.progress(min(pct, 1.0), text=msg)

    eval_summary = train_all_models(
        df=feat_df,
        sample_size=train_sample,
        run_cv=run_cv,
        progress_callback=_cb,
    )
    st.success(f"All 4 models trained and saved! Best model: **{eval_summary['best_model']}**")
else:
    eval_summary = load_evaluation_summary()

if not eval_summary or not eval_summary.get("models"):
    st.info("No saved model evaluation found yet. Click **Retrain All 4 Models** in the sidebar to run training.")
    st.stop()

models_list = eval_summary["models"]
best_name = eval_summary["best_model"]
best_m = next(m for m in models_list if m["model_name"] == best_name)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Best Performing Model", best_name, eval_summary.get("selection_criterion", ""))
with c2:
    render_kpi_card("Best Macro F1", f"{best_m['f1_macro']:.4f}", "Balanced across Low/Med/High")
with c3:
    render_kpi_card("Best Weighted F1", f"{best_m['f1_weighted']:.4f}", f"Accuracy: {best_m['accuracy']:.4f}")
with c4:
    render_kpi_card("Train / Test Split", f"{eval_summary['train_rows']:,} / {eval_summary['test_rows']:,}", "80/20 Stratified")

st.info(
    "**Model Selection Policy:** Because accident severity classes are imbalanced (~80% Low, ~17% Medium, ~3% High), "
    "TrafficGuard AI selects the best model using a composite of **Macro F1 (60%) + Weighted F1 (40%)** rather than raw Accuracy alone."
)

metrics_df = pd.DataFrame(
    [
        {
            "model_name": m["model_name"],
            "accuracy": m["accuracy"],
            "precision_macro": m["precision_macro"],
            "recall_macro": m["recall_macro"],
            "f1_macro": m["f1_macro"],
            "precision_weighted": m["precision_weighted"],
            "recall_weighted": m["recall_weighted"],
            "f1_weighted": m["f1_weighted"],
            "cv_f1_macro": m.get("cv_f1_macro"),
            "selection_score": m["selection_score"],
            "train_time_sec": m["train_time_sec"],
        }
        for m in models_list
    ]
)

st.subheader("Model Performance Comparison Table")
st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.plotly_chart(plot_model_comparison(metrics_df), use_container_width=True)

st.subheader("Confusion Matrices & Classification Reports")
chosen_detail = st.selectbox("Inspect Model Details", [m["model_name"] for m in models_list], index=[m["model_name"] for m in models_list].index(best_name))
detail_m = next(m for m in models_list if m["model_name"] == chosen_detail)

col_cm, col_rep = st.columns(2)
with col_cm:
    st.plotly_chart(plot_confusion_matrix(detail_m["confusion_matrix"], chosen_detail), use_container_width=True)
with col_rep:
    st.markdown(f"**Classification Report — {chosen_detail}**")
    rep_df = pd.DataFrame(detail_m["classification_report"]).T.round(4)
    st.dataframe(rep_df, use_container_width=True)

if eval_summary.get("feature_importances", {}).get(chosen_detail):
    st.subheader(f"Top Feature Importances — {chosen_detail}")
    fi_df = pd.DataFrame(eval_summary["feature_importances"][chosen_detail])
    st.dataframe(fi_df, use_container_width=True, hide_index=True)
