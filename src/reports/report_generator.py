"""
PDF and CSV report generators for TrafficGuard AI (Simarjeet Singh).
"""

from __future__ import annotations

from datetime import datetime
import io

from fpdf import FPDF
import pandas as pd


def generate_pdf_summary(
    profile: dict | None,
    eda_summary: dict,
    eval_summary: dict | None,
    hotspots_df: pd.DataFrame | None,
) -> bytes:
    """Generate a clean executive PDF summary report using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "TrafficGuard AI - Executive Project Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | GTBIT (GGSIPU) B.Tech CSE (Data Science)",
        ln=True,
    )
    pdf.ln(4)

    # Dataset Overview
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Dataset Overview", ln=True)
    pdf.set_font("Helvetica", "", 10)
    if profile:
        pdf.cell(0, 6, f"Source File: {profile.get('file_name', 'US_Accidents_March23.csv')}", ln=True)
        pdf.cell(0, 6, f"Full Dataset Rows: {profile.get('total_rows', 0):,} | Columns: {profile.get('total_columns', 46)}", ln=True)
    pdf.cell(0, 6, f"Analyzed Working Sample: {eda_summary.get('total_records', 0):,} records", ln=True)
    pdf.cell(0, 6, f"States Covered: {eda_summary.get('unique_states', 0)} | Cities: {eda_summary.get('unique_cities', 0):,}", ln=True)
    pdf.cell(0, 6, f"Average Severity: {eda_summary.get('avg_severity', 0.0)}", ln=True)
    pdf.ln(3)

    # ML Evaluation
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Machine Learning Model Evaluation (Chanjot Singh)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    if eval_summary and eval_summary.get("models"):
        pdf.cell(0, 6, f"Best Model Selected: {eval_summary.get('best_model', 'N/A')}", ln=True)
        pdf.cell(0, 6, f"Selection Criterion: {eval_summary.get('selection_criterion', 'Macro + Weighted F1')}", ln=True)
        pdf.ln(2)
        for m in eval_summary["models"]:
            line = (
                f"- {m['model_name']}: Acc={m['accuracy']:.4f}, "
                f"F1_Macro={m['f1_macro']:.4f}, F1_Weighted={m['f1_weighted']:.4f}"
            )
            pdf.cell(0, 6, line, ln=True)
    else:
        pdf.cell(0, 6, "Models not yet trained.", ln=True)
    pdf.ln(3)

    # Top Hotspots
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Top Geospatial Accident Hotspots (Anshdeep Singh)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    if hotspots_df is not None and not hotspots_df.empty:
        for _, row in hotspots_df.head(10).iterrows():
            line = (
                f"#{int(row['Rank'])} {row['City']}, {row['State']} | "
                f"Accidents: {int(row['Accident_Count']):,} | "
                f"Avg Sev: {row['Avg_Severity']} | Density: {row['Density_per_km2']}/km2"
            )
            pdf.cell(0, 6, line, ln=True)
    else:
        pdf.cell(0, 6, "No hotspot table generated yet.", ln=True)
    pdf.ln(4)

    # Team Contributions
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "4. Project Team Contributions", ln=True)
    pdf.set_font("Helvetica", "", 10)
    team = [
        "1. Chanjot Singh - Machine Learning, Model Training & Risk Prediction",
        "2. Ramneet Singh - Data Preprocessing, Feature Engineering & EDA",
        "3. Anshdeep Singh - Geospatial Hotspot Analysis & Interactive Mapping",
        "4. Simarjeet Singh - Streamlit Dashboard, Integration, Reports & Deployment",
    ]
    for member in team:
        pdf.cell(0, 6, member, ln=True)

    return bytes(pdf.output())


def generate_analytical_csv(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def generate_model_evaluation_csv(eval_summary: dict) -> bytes:
    models = eval_summary.get("models", [])
    rows = [
        {
            "Model": m["model_name"],
            "Accuracy": m["accuracy"],
            "Precision_Macro": m["precision_macro"],
            "Recall_Macro": m["recall_macro"],
            "F1_Macro": m["f1_macro"],
            "Precision_Weighted": m["precision_weighted"],
            "Recall_Weighted": m["recall_weighted"],
            "F1_Weighted": m["f1_weighted"],
            "CV_F1_Macro": m.get("cv_f1_macro"),
            "Selection_Score": m["selection_score"],
            "Train_Time_Sec": m["train_time_sec"],
        }
        for m in models
    ]
    return generate_analytical_csv(pd.DataFrame(rows))
