# -*- coding: utf-8 -*-
"""
VitalView — AI-Assisted Multi-Disease Screening
=================================================
A Streamlit application that screens for Diabetes, Heart Disease, and
Breast Cancer using ensembles of classic ML models.

Models, scalers and feature lists are cached once per session, inputs are
collected in forms so predictions run only on submit, and every model that
supports it reports a confidence score alongside its verdict.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

# --------------------------------------------------------------------------
# Page configuration & global styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="VitalView | AI Health Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent

CUSTOM_CSS = """
<style>
    :root {
        --vv-primary: #0F6E6B;
        --vv-primary-dark: #0A4F4D;
        --vv-accent: #2FBF9F;
        --vv-danger: #D7263D;
        --vv-danger-bg: #FDEBEC;
        --vv-safe-bg: #E9F8F3;
        --vv-ink: #16302E;
        --vv-muted: #5C6F6D;
    }

    #MainMenu, footer {visibility: hidden;}

    .stApp {
        background: linear-gradient(180deg, #F5FAF9 0%, #FFFFFF 35%);
    }

    .vv-hero {
        padding: 1.6rem 2rem;
        border-radius: 18px;
        background: linear-gradient(120deg, var(--vv-primary) 0%, var(--vv-primary-dark) 100%);
        color: #fff;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 110, 107, 0.25);
    }
    .vv-hero h1 { margin: 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.5px;}
    .vv-hero p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 1rem; }

    .vv-badge {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        padding: 0.15rem 0.7rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 0.5rem;
    }

    .vv-card {
        background: #fff;
        border: 1px solid #E4EEEC;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 2px 10px rgba(15,48,46,0.05);
        margin-bottom: 1rem;
        height: 100%;
    }
    .vv-card h4 { margin-top: 0; color: var(--vv-ink); }
    .vv-card p { color: var(--vv-muted); font-size: 0.92rem; }

    .vv-result-positive {
        background: var(--vv-danger-bg);
        border-left: 6px solid var(--vv-danger);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    .vv-result-negative {
        background: var(--vv-safe-bg);
        border-left: 6px solid var(--vv-accent);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    .vv-result-positive h3, .vv-result-negative h3 { margin: 0 0 0.2rem 0; color: var(--vv-ink); }
    .vv-result-positive span.tag { color: var(--vv-danger); font-weight: 700; }
    .vv-result-negative span.tag { color: #0E8F6F; font-weight: 700; }
    .vv-confidence { color: var(--vv-muted); font-size: 0.9rem; margin-top: 0.3rem; }

    .vv-disclaimer {
        background: #FFF7E6;
        border: 1px solid #F3D9A4;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 0.85rem;
        color: #6B4E10;
        margin-top: 1rem;
    }

    .vv-model-row {
        display: flex;
        justify-content: space-between;
        padding: 0.45rem 0.1rem;
        border-bottom: 1px dashed #E4EEEC;
        font-size: 0.92rem;
    }

    section[data-testid="stSidebar"] {
        background: #0A2E2C;
    }
    section[data-testid="stSidebar"] * { color: #EAF6F4 !important; }

    /* Field hint captions (e.g. "Plasma glucose... Normal: 70-140.") were
       using Streamlit's default low-contrast caption color, making them
       nearly invisible against the light background. Force a readable,
       clearly-visible color/weight instead. */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] span,
    div[data-testid="stForm"] small,
    small {
        color: var(--vv-ink) !important;
        opacity: 0.85 !important;
        font-size: 0.85rem !important;
        line-height: 1.35 !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DISCLAIMER_HTML = (
    '<div class="vv-disclaimer">⚠️ <b>Not a medical device.</b> VitalView provides '
    "educational, statistical estimates from machine-learning models trained on public "
    "research datasets. It cannot diagnose disease and is not a substitute for professional "
    "medical advice, testing, or care. Always consult a qualified clinician.</div>"
)


# --------------------------------------------------------------------------
# Asset loading (cached so files are read from disk once per session)
# --------------------------------------------------------------------------
def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_json(path):
    with open(path, "r") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading VitalView's screening models…")
def load_assets():
    pp = BASE_DIR / "Preprocessing Files"
    bf = BASE_DIR / "Best Features"
    md = BASE_DIR / "Models"

    assets = {}

    # ---------------- Diabetes ----------------
    d_pp = pp / "ML-Project-2-Diabetes_Prediction_Pre_Processing_Files"
    d_bf = bf / "ML-Project-2-Diabetes_Prediction_Best_Features"
    d_md = md / "ML-Project-2-Diabetes_Prediction_Models"
    assets["diabetes"] = {
        "columns": _load_pickle(d_pp / "columns.pkl"),
        "scaler": _load_pickle(d_pp / "scaler.pkl"),
        "features": {
            "Support Vector Classifier": _load_json(d_bf / "best_features_svc.json"),
            "Logistic Regression": _load_json(d_bf / "best_features_lr.json"),
            "Random Forest": _load_json(d_bf / "best_features_rfc.json"),
        },
        "models": {
            "Support Vector Classifier": _load_pickle(d_md / "diabetes_disease_trained_svc_model.sav"),
            "Logistic Regression": _load_pickle(d_md / "diabetes_disease_trained_lr_model.sav"),
            "Random Forest": _load_pickle(d_md / "diabetes_disease_trained_rfc_model.sav"),
        },
        "primary": "Random Forest",
    }

    # ---------------- Heart Disease ----------------
    h_pp = pp / "ML-Project-9-Heart_Disease_Prediction_Pre_Processing_Files"
    h_bf = bf / "ML-Project-9-Heart_Disease_Prediction_Best_Features"
    h_md = md / "ML-Project-9-Heart_Disease_Prediction_Models"
    assets["heart"] = {
        "columns": _load_pickle(h_pp / "columns.pkl"),
        "cat_columns": _load_pickle(h_pp / "cat_columns.pkl"),
        "encoder": _load_pickle(h_pp / "encoder.pkl"),
        "encoded_columns": _load_pickle(h_pp / "encoded_columns.pkl"),
        "training_columns": _load_pickle(h_pp / "training_columns.pkl"),
        "scaler": _load_pickle(h_pp / "scaler.pkl"),
        "features": {
            "XGBoost": _load_json(h_bf / "best_features_xgb.json"),
            "Random Forest": _load_json(h_bf / "best_features_rfc.json"),
            "Logistic Regression": _load_json(h_bf / "best_features_lr.json"),
        },
        "models": {
            "XGBoost": _load_pickle(h_md / "heart_disease_trained_xgb_model.sav"),
            "Random Forest": _load_pickle(h_md / "heart_disease_trained_rfc_model.sav"),
            "Logistic Regression": _load_pickle(h_md / "heart_disease_trained_lr_model.sav"),
        },
        "primary": "XGBoost",
    }

    # ---------------- Breast Cancer ----------------
    b_pp = pp / "ML-Project-19-Breast_Cancer_Classification_Pre_Processing_Files"
    b_bf = bf / "ML-Project-19-Breast_Cancer_Classification_Best_Features"
    b_md = md / "ML-Project-19-Breast_Cancer_Classification_Models"
    assets["breast_cancer"] = {
        "columns": _load_pickle(b_pp / "columns.pkl"),
        "scaler": _load_pickle(b_pp / "scaler.pkl"),
        "features": {
            "Logistic Regression": _load_json(b_bf / "best_features_lr.json"),
            "XGBoost": _load_json(b_bf / "best_features_xgb.json"),
            "K-Nearest Neighbors": _load_json(b_bf / "best_features_knn.json"),
        },
        "models": {
            "Logistic Regression": _load_pickle(b_md / "parkinsons_disease_trained_lr_model.sav"),
            "XGBoost": _load_pickle(b_md / "parkinsons_disease_trained_xgb_model.sav"),
            "K-Nearest Neighbors": _load_pickle(b_md / "parkinsons_disease_trained_knn_model.sav"),
        },
        "primary": "XGBoost",
    }

    return assets


ASSETS = load_assets()


# --------------------------------------------------------------------------
# Shared prediction helpers
# --------------------------------------------------------------------------
def _predict_all(models: dict, features: dict, df: pd.DataFrame) -> dict:
    """Run every model in `models` on the appropriately-subset feature frame
    and return {model_name: {"pred": int, "conf": float|None}}."""
    results = {}
    for name, model in models.items():
        X = df[features[name]]
        pred = int(model.predict(X)[0])
        conf = None
        if hasattr(model, "predict_proba"):
            try:
                conf = float(np.max(model.predict_proba(X)[0]) * 100)
            except Exception:
                conf = None
        results[name] = {"pred": pred, "conf": conf}
    return results


def diabetes_prediction(input_data):
    a = ASSETS["diabetes"]
    df = pd.DataFrame([input_data], columns=a["columns"])
    df[a["columns"]] = a["scaler"].transform(df[a["columns"]])
    return _predict_all(a["models"], a["features"], df)


def heart_disease_prediction(input_data):
    a = ASSETS["heart"]
    df = pd.DataFrame([input_data], columns=a["columns"])
    df[a["cat_columns"]] = df[a["cat_columns"]].astype("str")

    encoded = a["encoder"].transform(df[a["cat_columns"]])
    encoded_df = pd.DataFrame(encoded, columns=a["encoded_columns"])

    merged = pd.concat(
        [df.drop(a["cat_columns"], axis=1).reset_index(drop=True), encoded_df], axis=1
    )
    scaled = a["scaler"].transform(merged)
    final_df = pd.DataFrame(scaled, columns=a["training_columns"])

    return _predict_all(a["models"], a["features"], final_df)


def breast_cancer_prediction(input_data):
    a = ASSETS["breast_cancer"]
    df = pd.DataFrame([input_data], columns=a["columns"])
    df[a["columns"]] = a["scaler"].transform(df[a["columns"]])
    return _predict_all(a["models"], a["features"], df)


# --------------------------------------------------------------------------
# UI rendering helpers
# --------------------------------------------------------------------------
def render_verdict(results: dict, primary: str, positive_label: str, negative_label: str):
    """Show the primary model's verdict as a big card, then an expander with
    every model's individual call and a simple majority consensus."""
    primary_result = results[primary]
    is_positive = primary_result["pred"] == 1

    css_class = "vv-result-positive" if is_positive else "vv-result-negative"
    label = positive_label if is_positive else negative_label
    tag = "Elevated risk" if is_positive else "Low risk"

    conf_html = ""
    if primary_result["conf"] is not None:
        conf_html = f'<div class="vv-confidence">Model confidence: {primary_result["conf"]:.1f}% &nbsp;·&nbsp; primary model: {primary}</div>'
    else:
        conf_html = f'<div class="vv-confidence">Primary model: {primary}</div>'

    st.markdown(
        f"""
        <div class="{css_class}">
            <h3><span class="tag">{tag}.</span> {label}</h3>
            {conf_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    votes = [r["pred"] for r in results.values()]
    consensus_positive = sum(votes)
    total = len(votes)
    st.caption(
        f"Ensemble agreement: {consensus_positive}/{total} model(s) flagged elevated risk."
    )

    with st.expander("🔬 See the breakdown by individual model"):
        for name, r in results.items():
            verdict = positive_label if r["pred"] == 1 else negative_label
            conf_txt = f"{r['conf']:.1f}% confidence" if r["conf"] is not None else "confidence n/a"
            st.markdown(
                f'<div class="vv-model-row"><span>{name}</span>'
                f'<span>{verdict} &nbsp;·&nbsp; {conf_txt}</span></div>',
                unsafe_allow_html=True,
            )


def guided_number_input(label, hint, **kwargs):
    """A number_input with a visible caption underneath showing what to
    enter / a typical value range, instead of relying on a hover tooltip."""
    value = st.number_input(label, **kwargs)
    st.caption(f"ℹ️ {hint}")
    return value


def section_header(title, subtitle):
    st.markdown(
        f"""
        <div class="vv-hero">
            <span class="vv-badge">VITALVIEW SCREENING</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def home_page():
    section_header(
        "VitalView",
        "AI-assisted screening across four conditions — one consistent, explainable interface.",
    )

    cols = st.columns(3)
    cards = [
        ("💉", "Diabetes", "8 clinical markers (glucose, BMI, insulin, and more) screened with 3 models."),
        ("❤️", "Heart Disease", "13 cardiac indicators evaluated by XGBoost, Random Forest & Logistic Regression."),
        ("🎗️", "Breast Cancer", "30 tumor-cell measurements classified as benign or malignant."),
    ]
    for col, (icon, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="vv-card"><h4>{icon} {title}</h4><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### How it works")
    st.markdown(
        """
        1. **Pick a module** from the sidebar.
        2. **Enter the relevant clinical values** — hover the ⓘ next to each field for guidance.
        3. **Submit** to get a plain-language verdict plus a confidence score.
        4. **Expand "See the breakdown"** to compare what each individual model predicted.
        """
    )
    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)


def diabetes_page():
    section_header("Diabetes Screening", "Based on the Pima Indians Diabetes dataset.")

    st.markdown(
        "Enter the values from a recent blood panel / checkup below. "
        "Typical ranges shown under each field are from the reference dataset — "
        "use them as a guide, not a diagnosis."
    )

    with st.form("diabetes_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pregnancies = guided_number_input(
                "Pregnancies", "Number of times pregnant. Typical: 0–6.",
                min_value=0, max_value=20, step=1,
            )
        with c2:
            glucose = guided_number_input(
                "Glucose (mg/dL)", "Plasma glucose, 2h oral glucose tolerance test. Normal: 70–140.",
                min_value=0.0, max_value=300.0, step=1.0,
            )
        with c3:
            blood_pressure = guided_number_input(
                "Blood Pressure (mm Hg)", "Diastolic blood pressure. Normal: 60–80.",
                min_value=0.0, max_value=200.0, step=1.0,
            )
        with c4:
            skin_thickness = guided_number_input(
                "Skin Thickness (mm)", "Triceps skin fold thickness. Typical: 0–32.",
                min_value=0.0, max_value=100.0, step=1.0,
            )

        c5, c6, c7, c8 = st.columns(4)
        with c5:
            insulin = guided_number_input(
                "Insulin (mu U/mL)", "2-hour serum insulin. Typical: 0–130 (enter 0 if unknown).",
                min_value=0.0, max_value=900.0, step=1.0,
            )
        with c6:
            bmi = guided_number_input(
                "BMI", "Weight (kg) ÷ height² (m). Healthy range: 18.5–24.9.",
                min_value=0.0, max_value=70.0, step=0.1, format="%.1f",
            )
        with c7:
            dpf = guided_number_input(
                "Diabetes Pedigree Function", "Family-history-based likelihood score. Typical: 0.08–0.6.",
                min_value=0.0, max_value=3.0, step=0.001, format="%.3f",
            )
        with c8:
            age = guided_number_input(
                "Age (years)", "Age in years.",
                min_value=1, max_value=120, step=1,
            )

        submitted = st.form_submit_button("Analyze", use_container_width=True)

    if submitted:
        input_data = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
        results = diabetes_prediction(input_data)
        render_verdict(results, ASSETS["diabetes"]["primary"], "Indicators consistent with diabetes.", "No strong indicators of diabetes.")

    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)


def heart_disease_page():
    section_header("Heart Disease Screening", "13 clinical & diagnostic-test indicators, evaluated by 3 models.")

    st.markdown(
        "These fields come from a standard cardiac workup (physical exam, blood test, "
        "resting ECG, and exercise stress test). Enter what's on your report — the "
        "captions below each field explain what's being asked for."
    )

    with st.form("heart_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = guided_number_input(
                "Age (years)", "Age in years. Dataset range: 29–77.",
                min_value=1, max_value=120, step=1,
            )
        with c2:
            sex_label = st.selectbox("Sex", ("Male", "Female"))
            st.caption("ℹ️ Biological sex as recorded on the medical report.")
            sex = 1 if sex_label == "Male" else 0
        with c3:
            cp_label = st.selectbox(
                "Chest Pain Type", ("0 – Typical angina", "1 – Atypical angina", "2 – Non-anginal pain", "3 – Asymptomatic")
            )
            st.caption("ℹ️ How your doctor classified any chest pain.")
            chest_pain = int(cp_label[0])

        c4, c5, c6 = st.columns(3)
        with c4:
            resting_bp = guided_number_input(
                "Resting Blood Pressure (mm Hg)", "Systolic BP at rest. Normal: ~120. Dataset range: 94–200.",
                min_value=0.0, max_value=260.0, step=1.0,
            )
        with c5:
            cholestoral = guided_number_input(
                "Serum Cholesterol (mg/dl)", "Total cholesterol from a blood test. Desirable: below 200.",
                min_value=0.0, max_value=700.0, step=1.0,
            )
        with c6:
            fbs_label = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ("False", "True"))
            st.caption("ℹ️ Was your fasting blood sugar above 120 mg/dl on a blood test?")
            fasting_blood_sugar = 1 if fbs_label == "True" else 0

        c7, c8, c9 = st.columns(3)
        with c7:
            ecg_label = st.selectbox(
                "Resting ECG Results",
                ("0 – Normal", "1 – ST-T wave abnormality", "2 – Left ventricular hypertrophy", "3 – Other abnormality"),
            )
            st.caption("ℹ️ Result category from a resting electrocardiogram.")
            resting_ecg = int(ecg_label[0])
        with c8:
            max_hr = guided_number_input(
                "Maximum Heart Rate Achieved", "Peak heart rate reached during a stress test. Typical: 130–170.",
                min_value=0.0, max_value=250.0, step=1.0,
            )
        with c9:
            angina_label = st.selectbox("Exercise-Induced Angina", ("No", "Yes"))
            st.caption("ℹ️ Did chest pain occur during exercise/stress testing?")
            exercise_induced_angina = 1 if angina_label == "Yes" else 0

        c10, c11, c12 = st.columns(3)
        with c10:
            oldpeak = guided_number_input(
                "Oldpeak (ST depression)", "ST depression induced by exercise, relative to rest. 0 = none. Dataset range: 0–6.2.",
                min_value=0.0, max_value=10.0, step=0.1, format="%.1f",
            )
        with c11:
            slope_label = st.selectbox("Slope of Peak Exercise ST Segment", ("0 – Upsloping", "1 – Flat", "2 – Downsloping"))
            st.caption("ℹ️ Shape of the ST segment at peak exercise, from the stress test ECG.")
            slope_of_peak_exercise = int(slope_label[0])
        with c12:
            vessels_label = st.selectbox("Number of Major Vessels Colored by Fluoroscopy", ("0", "1", "2", "3", "4"))
            st.caption("ℹ️ From a fluoroscopy/angiogram report — how many major vessels showed dye.")
            number_of_major_vessels = int(vessels_label)

        c13, _, _ = st.columns(3)
        with c13:
            thal_label = st.selectbox("Thalassemia", ("0 – Unknown", "1 – Normal", "2 – Fixed defect", "3 – Reversible defect"))
            st.caption("ℹ️ Thalassemia blood-disorder test result, if you have one.")
            thal = int(thal_label[0])

        submitted = st.form_submit_button("Analyze", use_container_width=True)

    if submitted:
        input_data = [
            age, sex, chest_pain, resting_bp, cholestoral, fasting_blood_sugar,
            resting_ecg, max_hr, exercise_induced_angina, oldpeak,
            slope_of_peak_exercise, number_of_major_vessels, thal,
        ]
        results = heart_disease_prediction(input_data)
        render_verdict(results, ASSETS["heart"]["primary"], "Indicators consistent with heart disease.", "No strong indicators of heart disease.")

    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)


def breast_cancer_page():
    section_header("Breast Cancer Screening", "30 tumor-cell nucleus measurements, classified as benign or malignant.")

    st.markdown(
        "These 30 values come from a digitized image of a fine-needle aspirate (FNA) of a "
        "breast mass — a pathology lab report, not something measured at home. Each field "
        "shows the range seen in the reference dataset so you can sanity-check your numbers."
    )

    labels = [
        ("mean radius", "6.98 – 28.11"), ("mean texture", "9.71 – 39.28"), ("mean perimeter", "43.8 – 188.5"),
        ("mean area", "143.5 – 2501"), ("mean smoothness", "0.053 – 0.163"),
        ("mean compactness", "0.019 – 0.345"), ("mean concavity", "0.000 – 0.427"),
        ("mean concave points", "0.000 – 0.201"), ("mean symmetry", "0.106 – 0.304"),
        ("mean fractal dimension", "0.050 – 0.097"),
        ("radius error", "0.11 – 2.87"), ("texture error", "0.36 – 4.89"), ("perimeter error", "0.76 – 21.98"),
        ("area error", "6.8 – 542.2"), ("smoothness error", "0.002 – 0.031"),
        ("compactness error", "0.002 – 0.135"), ("concavity error", "0.000 – 0.396"),
        ("concave points error", "0.000 – 0.053"), ("symmetry error", "0.008 – 0.079"),
        ("fractal dimension error", "0.001 – 0.030"),
        ("worst radius", "7.93 – 36.04"), ("worst texture", "12.0 – 49.5"), ("worst perimeter", "50.4 – 251.2"),
        ("worst area", "185.2 – 4254"), ("worst smoothness", "0.071 – 0.223"),
        ("worst compactness", "0.027 – 1.058"), ("worst concavity", "0.000 – 1.252"),
        ("worst concave points", "0.000 – 0.291"), ("worst symmetry", "0.156 – 0.664"),
        ("worst fractal dimension", "0.055 – 0.208"),
    ]

    with st.form("breast_cancer_form"):
        values = {}
        cols = st.columns(3)
        for i, (label, range_hint) in enumerate(labels):
            with cols[i % 3]:
                values[label] = guided_number_input(
                    label, f"Dataset range: {range_hint}.", format="%.6f",
                )
        submitted = st.form_submit_button("Analyze", use_container_width=True)

    if submitted:
        input_data = [values[label] for label, _ in labels]
        results = breast_cancer_prediction(input_data)
        # Model convention (per training notebook): 0 = Malignant, 1 = Benign
        inverted_results = {
            name: {"pred": 1 - r["pred"], "conf": r["conf"]} for name, r in results.items()
        }
        render_verdict(inverted_results, ASSETS["breast_cancer"]["primary"], "Cell measurements consistent with a malignant tumor.", "Cell measurements consistent with a benign tumor.")

    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
def main():
    with st.sidebar:
        st.markdown(
            '<h2 style="margin-bottom:0;">🩺 VitalView</h2>'
            '<p style="opacity:0.75;margin-top:0;font-size:0.85rem;">AI-assisted health screening</p>',
            unsafe_allow_html=True,
        )
        selected = option_menu(
            None,
            ["Home", "Diabetes", "Heart Disease", "Breast Cancer"],
            icons=["house", "capsule", "activity", "virus"],
            default_index=0,
        )
        st.markdown("---")
        st.caption("VitalView v2.0 · for educational use only")

    if selected == "Home":
        home_page()
    elif selected == "Diabetes":
        diabetes_page()
    elif selected == "Heart Disease":
        heart_disease_page()
    elif selected == "Breast Cancer":
        breast_cancer_page()


if __name__ == "__main__":
    main()
