"""Page 7 — Risk Prediction Interface (Chanjot Singh)."""

import plotly.express as px
import streamlit as st

from src.config import RISK_COLORS
from src.models.model_utils import list_available_saved_models, load_evaluation_summary
from src.models.predict import SCIENTIFIC_LIMITATION_NOTE, predict_risk
from src.visualization.charts import apply_dark_theme
from src.visualization.dashboard import (
    get_cached_working_data,
    render_page_header,
    render_sidebar_status,
)

render_page_header(
    "Traffic Accident Severity Risk Prediction",
    "Predict conditional accident severity risk (Low / Medium / High) using trained ML pipelines",
    owner="Chanjot Singh",
)

_, feat_df, meta, _ = get_cached_working_data()
render_sidebar_status(meta)

available_models = list_available_saved_models()
eval_summary = load_evaluation_summary()

if not available_models:
    st.error("No trained models found on disk. Please go to **8. Model Comparison** to train models first.")
    st.stop()

best_default = eval_summary.get("best_model") if eval_summary else available_models[0]
default_idx = available_models.index(best_default) if best_default in available_models else 0
selected_model = st.sidebar.selectbox("Select Trained Model", available_models, index=default_idx)

st.warning(SCIENTIFIC_LIMITATION_NOTE)

states = sorted(feat_df["State"].dropna().unique().tolist()) if "State" in feat_df.columns else ["CA", "TX", "FL", "NY"]
day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weather_options = ["Clear", "Cloudy", "Rain", "Fog/Haze", "Snow/Ice", "Thunderstorm", "Windy"]

with st.form("risk_prediction_form"):
    st.subheader("Enter Location, Temporal, Weather & Road Conditions")
    c1, c2, c3 = st.columns(3)
    with c1:
        state = st.selectbox("State", states, index=states.index("CA") if "CA" in states else 0)
        lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=34.0522, format="%.4f")
        lng = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=-118.2437, format="%.4f")
        hour = st.slider("Hour of Day (0–23)", 0, 23, 17)
        day_name = st.selectbox("Day of Week", day_names, index=4)
    with c2:
        month = st.slider("Month (1–12)", 1, 12, 11)
        weather = st.selectbox("Weather Condition", weather_options, index=2)
        day_night = st.radio("Lighting", ["Day", "Night"], horizontal=True)
        temp = st.slider("Temperature (°F)", -20.0, 120.0, 62.0)
        humidity = st.slider("Humidity (%)", 0.0, 100.0, 75.0)
    with c3:
        visibility = st.slider("Visibility (miles)", 0.0, 20.0, 4.0, step=0.5)
        wind_speed = st.slider("Wind Speed (mph)", 0.0, 80.0, 12.0)
        pressure = st.slider("Pressure (in)", 27.0, 32.0, 29.85, step=0.05)
        st.markdown("**Road Characteristics**")
        rc1, rc2 = st.columns(2)
        with rc1:
            junction = st.checkbox("Junction", value=True)
            traffic_signal = st.checkbox("Traffic Signal", value=True)
            crossing = st.checkbox("Crossing", value=False)
            stop = st.checkbox("Stop Sign", value=False)
        with rc2:
            railway = st.checkbox("Railway", value=False)
            roundabout = st.checkbox("Roundabout", value=False)
            bump = st.checkbox("Speed Bump", value=False)
            give_way = st.checkbox("Give Way", value=False)

    submitted = st.form_submit_button("Predict Severity Risk", type="primary", use_container_width=True)

if submitted:
    inputs = {
        "State": state,
        "Start_Lat": lat,
        "Start_Lng": lng,
        "Hour": hour,
        "DayOfWeek": day_names.index(day_name),
        "Month": month,
        "Weather_Condition": weather,
        "DayNight": day_night,
        "Temperature(F)": temp,
        "Humidity(%)": humidity,
        "Visibility(mi)": visibility,
        "Wind_Speed(mph)": wind_speed,
        "Pressure(in)": pressure,
        "Junction": junction,
        "Traffic_Signal": traffic_signal,
        "Crossing": crossing,
        "Stop": stop,
        "Railway": railway,
        "Roundabout": roundabout,
        "Bump": bump,
        "Give_Way": give_way,
    }
    try:
        result = predict_risk(inputs, model_name=selected_model)
        pred = result["predicted_risk"]
        badge_cls = f"tg-badge-{pred.lower()}"

        res_l, res_r = st.columns([1, 1])
        with res_l:
            st.markdown(f"### Predicted Risk Category: <span class='{badge_cls}'>{pred} Risk</span>", unsafe_allow_html=True)
            st.write(f"**Model Used:** {result['model_used']}")
            st.markdown("**Key Contextual Factors:**")
            for factor in result["key_factors"]:
                st.write(f"- {factor}")

        with res_r:
            if result["probabilities"]:
                prob_df = [
                    {"Risk_Level": k, "Probability": v}
                    for k, v in result["probabilities"].items()
                ]
                fig_p = px.bar(
                    prob_df,
                    x="Risk_Level",
                    y="Probability",
                    color="Risk_Level",
                    color_discrete_map=RISK_COLORS,
                    text_auto=".1%",
                )
                fig_p.update_yaxes(range=[0, 1.05])
                st.plotly_chart(apply_dark_theme(fig_p, "Predicted Class Probabilities", height=300), use_container_width=True)
    except Exception as exc:
        st.error(f"Prediction error: {exc}")
