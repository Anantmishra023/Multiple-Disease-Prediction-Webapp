"""Aegis Health Atlas: unique multi-disease prediction frontend."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_option_menu import option_menu

from ml_code.DiseaseModel import DiseaseModel
from ml_code.helper import prepare_symptoms_array


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Multiple Disease Risk Screening",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_models():
    return {
        "diabetes": joblib.load(BASE_DIR / "models/diabetes_model.sav"),
        "heart": joblib.load(BASE_DIR / "models/heart_disease_model.sav"),
        "lung": joblib.load(BASE_DIR / "models/lung_cancer_model.sav"),
        "parkinson": joblib.load(BASE_DIR / "models/parkinsons_model.sav"),
        "breast": joblib.load(BASE_DIR / "models/breast_cancer.sav"),
        "chronic_kidney": joblib.load(BASE_DIR / "models/chronic_model.sav"),
        "hepatitis": joblib.load(BASE_DIR / "models/hepititisc_model.sav"),
        "liver": joblib.load(BASE_DIR / "models/liver_model.sav"),
    }


MODELS = load_models()


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Source+Sans+3:wght@400;600;700&display=swap');

        :root {
            --ink: #0e1a2b;
            --teal: #1f9d8b;
            --sky: #4ea8de;
            --coral: #ef6f6c;
            --amber: #f3c96b;
            --mint: #e6f6ef;
            --paper: #f7fbff;
        }

        .stApp {
            font-family: 'Source Sans 3', sans-serif;
            color: var(--ink);
            background:
                radial-gradient(900px 420px at 3% 10%, rgba(31, 157, 139, 0.09), transparent 60%),
                radial-gradient(820px 400px at 97% 13%, rgba(78, 168, 222, 0.08), transparent 56%),
                radial-gradient(760px 360px at 50% 98%, rgba(243, 201, 107, 0.09), transparent 58%),
                linear-gradient(125deg, #e8eef3 0%, #dde7ef 45%, #e7e2da 100%);
        }

        h1, h2, h3, h4 {
            font-family: 'Outfit', sans-serif;
            letter-spacing: 0.01em;
        }

        div[data-testid='stSidebar'] {
            background: linear-gradient(180deg, #f3f8ff 0%, #edf7f4 100%);
            border-right: 1px solid rgba(21, 34, 56, 0.1);
        }

        .panel {
            border: 1px solid rgba(21, 34, 56, 0.1);
            border-radius: 18px;
            padding: 1.1rem 1.2rem;
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(4px);
            box-shadow: 0 14px 28px rgba(21, 34, 56, 0.07);
            animation: fadeUp .45s ease-out;
            margin-bottom: 1rem;
        }

        .hero {
            border-radius: 22px;
            border: 1px solid rgba(21, 34, 56, 0.1);
            padding: 1.35rem 1.5rem;
            background:
                linear-gradient(135deg, rgba(238, 246, 243, 0.95), rgba(226, 237, 244, 0.95));
            box-shadow: 0 18px 36px rgba(21, 34, 56, 0.08);
            margin-bottom: 1rem;
            animation: fadeUp .55s ease-out;
        }

        .badge {
            display: inline-block;
            font-size: 0.82rem;
            font-weight: 700;
            color: #0f3442;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--teal), #75d9cc);
            padding: 0.22rem 0.72rem;
            margin-bottom: 0.58rem;
        }

        .kpi {
            border-radius: 14px;
            border: 1px solid rgba(21, 34, 56, 0.08);
            background: linear-gradient(140deg, rgba(228,236,244,0.94), rgba(218,230,240,0.92));
            padding: 0.75rem;
            text-align: center;
            min-height: 94px;
        }

        .kpi-title {
            font-size: 0.78rem;
            font-weight: 700;
            opacity: 1;
            color: #223752;
            letter-spacing: 0.02em;
        }

        .kpi-value {
            font-family: 'Outfit', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: #0d223b;
            margin-top: 0.18rem;
        }

        .result-safe, .result-risk {
            border-radius: 14px;
            border: 1px solid rgba(21, 34, 56, 0.12);
            padding: 0.85rem 1rem;
            margin: 0.65rem 0 0.95rem;
            animation: fadeUp .35s ease-out;
        }

        .result-safe {
            background: linear-gradient(120deg, rgba(215, 240, 228, 0.95), rgba(233, 244, 238, 0.95));
        }

        .result-risk {
            background: linear-gradient(120deg, rgba(248, 222, 216, 0.95), rgba(243, 229, 225, 0.95));
        }

        .stButton > button {
            border: 0;
            border-radius: 14px;
            font-weight: 700;
            padding: 0.62rem 1.03rem;
            color: #ffffff;
            background: linear-gradient(92deg, #1f9d8b, #4ea8de 55%, #ef6f6c 100%);
            box-shadow: 0 10px 22px rgba(31, 157, 139, 0.22);
        }

        .stTextInput label, .stNumberInput label, .stSelectbox label, .stMultiSelect label {
            color: #122946 !important;
            font-weight: 600 !important;
        }

        .stTextInput input,
        .stNumberInput input {
            background: #eef3f8 !important;
            color: #172b4d !important;
            border: 1px solid #b9c7d6 !important;
        }

        div[data-baseweb="select"] > div {
            background: #eef3f8 !important;
            color: #172b4d !important;
            border: 1px solid #b9c7d6 !important;
        }

        .stCaption {
            color: #2f4a68 !important;
        }

        p, li, span, label {
            color: #13273f;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            transition: .18s ease;
        }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title, subtitle, tag):
    st.markdown(
        f"""
        <section class="hero">
            <div class="badge">{tag}</div>
            <h1 style="margin:0.08rem 0 0.3rem 0;">{title}</h1>
            <p style="margin:0; font-size:1.02rem;">{subtitle}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def kpi_strip(items):
    cols = st.columns(len(items))
    for idx, (title, value) in enumerate(items):
        with cols[idx]:
            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-title">{title}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def result_card(is_risk, heading, detail):
    css_class = "result-risk" if is_risk else "result-safe"
    icon = "⚠️" if is_risk else "✅"
    st.markdown(
        f"""
        <div class="{css_class}">
            <h4 style="margin:0 0 .2rem 0;">{icon} {heading}</h4>
            <p style="margin:0;">{detail}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def image_if_exists(path, caption, compact=False, width=None):
    try:
        if compact:
            left, center, right = st.columns([0.08, 0.84, 0.08])
            with center:
                if width:
                    st.image(Image.open(path), caption=caption, width=width)
                else:
                    st.image(Image.open(path), caption=caption, use_container_width=True)
        else:
            if width:
                st.image(Image.open(path), caption=caption, width=width)
            else:
                st.image(Image.open(path), caption=caption, use_container_width=True)
    except FileNotFoundError:
        st.caption("Optional image not found on this machine.")


def show_disclaimer():
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align:center; padding:.2rem 0 .9rem;'>
            <small>
            Educational screening support only. This app is not a medical diagnosis tool.
            Consult licensed healthcare professionals for diagnosis and treatment.
            </small>
        </div>
        """,
        unsafe_allow_html=True,
    )


def centered_action_button(label, key):
    left, center, right = st.columns([1, 1, 1])
    with center:
        return st.button(label, key=key)


inject_styles()

with st.sidebar:
    st.markdown("Multi-Disease Risk Screening")
    st.caption("Screening insights across 4 disease modules")
    selected = option_menu(
        "Navigator",
        [
            "Disease Prediction",
            "Diabetes Prediction",
            "Heart disease Prediction",
            "Lung Cancer Prediction",
            "Parkinson Prediction",
            "Liver Prediction",
            "Hepatitis Prediction",
            "Chronic Kidney Prediction",
            "Breast Cancer Prediction",
        ],
        icons=[
            "clipboard2-pulse",
            "activity",
            "heart-pulse",
            "lungs",
            "person-lines-fill",
            "capsule",
            "shield-plus",
            "droplet-half",
            "gender-female",
        ],
        default_index=0,
        styles={
            "container": {
                "padding": "0.4rem",
                "background-color": "rgba(255,255,255,0.65)",
                "border": "1px solid rgba(21,34,56,0.10)",
                "border-radius": "14px",
            },
            "icon": {"color": "#1f4e79", "font-size": "17px"},
            "nav-link": {
                "font-size": "17px",
                "text-align": "left",
                "margin": "2px",
                "color": "#16324f",
                "border-radius": "10px",
                "padding": "10px 12px",
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, #1f9d8b 0%, #4ea8de 65%, #ef6f6c 100%)",
                "color": "white",
                "font-weight": "700",
            },
        },
    )


if selected == "Disease Prediction":
    disease_model = DiseaseModel()
    disease_model.load_xgboost("model/xgboost_model.json")

    hero(
        "Symptom Atlas",
        "Select symptoms and generate a likely condition profile with confidence and precautions.",
        "General Disease Explorer",
    )
    kpi_strip([
        ("Model", "XGBoost"),
        ("Inputs", "Symptoms"),
        ("Output", "Condition + Care Tips"),
    ])

    symptoms = st.multiselect("Select symptoms", options=disease_model.all_symptoms)
    X = prepare_symptoms_array(symptoms)

    if centered_action_button("Analyze Symptoms", key="disease_predict"):
        if not symptoms:
            st.warning("Please select at least one symptom.")
        else:
            prediction, prob = disease_model.predict(X)
            result_card(True, f"Likely Condition: {prediction}", f"Model confidence: {prob * 100:.2f}%")

            tab1, tab2 = st.tabs(["Condition Description", "Precaution Checklist"])
            with tab1:
                st.write(disease_model.describe_predicted_disease())
            with tab2:
                for i, item in enumerate(disease_model.predicted_disease_precautions()[:4], start=1):
                    st.write(f"{i}. {item}")


elif selected == "Diabetes Prediction":
    hero(
        "Glucose Risk Lens",
        "Evaluate diabetic risk indicators from key metabolic and demographic features.",
        "Diabetes Module",
    )
    kpi_strip([
        ("Features", "8"),
        ("Focus", "Metabolic Profile"),
        ("Model", "Binary Classifier"),
    ])

    c1, c2 = st.columns([1.15, 1])
    with c1:
        name = st.text_input("Patient name", placeholder="John Doe")

        col1, col2, col3 = st.columns(3)
        with col1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
            skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
            pedigree = st.number_input("Diabetes Pedigree", min_value=0.0, max_value=3.0, value=0.5)
        with col2:
            glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=120)
            insulin = st.number_input("Insulin (mIU/L)", min_value=0, max_value=900, value=80)
            age = st.number_input("Age", min_value=1, max_value=120, value=30)
        with col3:
            blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=0, max_value=200, value=80)
            bmi = st.number_input("BMI (kg/m2)", min_value=0.0, max_value=70.0, value=25.0)

        if centered_action_button("Run Diabetes Screening", key="diabetes_predict"):
            prediction = MODELS["diabetes"].predict(
                [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age]]
            )
            is_risk = int(prediction[0]) == 1

            if is_risk:
                result_card(True, "Potential Diabetes Risk Detected", "Please consult a clinician for confirmatory testing.")
                image_if_exists("positive.jpg", "Screening outcome")
            else:
                result_card(False, "No Significant Diabetes Risk Detected", "Maintain healthy nutrition, activity, and routine checks.")
                image_if_exists("negative.jpg", "Screening outcome")

            if name:
                st.info(f"Result prepared for {name}.")

    with c2:
        image_if_exists("d3.jpg", "Diabetes risk visual")
        st.caption("Tip: Enter realistic lab values for more meaningful screening output.")


elif selected == "Heart disease Prediction":
    hero(
        "Cardio Signal Studio",
        "Capture cardiovascular markers and estimate potential heart disease risk.",
        "Heart Module",
    )
    kpi_strip([
        ("Features", "13"),
        ("Focus", "Cardio Risk"),
        ("Model", "Binary Classifier"),
    ])

    left, right = st.columns([1.35, 0.72])
    with left:
        name = st.text_input("Patient name", placeholder="John Doe", key="heart_name")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=40, key="heart_age")
            trestbps = st.number_input("Resting BP", min_value=0, max_value=300, value=120, key="heart_bp")
            thalach = st.number_input("Max Heart Rate", min_value=0, max_value=300, value=150, key="heart_thalach")
            ca = st.number_input("Major Vessels (0-3)", min_value=0, max_value=3, value=0, key="heart_ca")

        with col2:
            sex_option = st.selectbox("Gender", ["Male", "Female"], key="heart_sex")
            sex = 1 if sex_option == "Male" else 0
            chol = st.number_input("Cholesterol", min_value=0, max_value=700, value=200, key="heart_chol")
            oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, key="heart_oldpeak")
            thal_options = ["Normal", "Fixed Defect", "Reversible Defect"]
            thal = thal_options.index(st.selectbox("Thalassemia", thal_options, key="heart_thal"))

        with col3:
            cp_options = ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"]
            cp = cp_options.index(st.selectbox("Chest Pain Type", cp_options, key="heart_cp"))
            restecg_options = ["Normal", "ST-T Wave Abnormality", "LV Hypertrophy"]
            restecg = restecg_options.index(st.selectbox("Resting ECG", restecg_options, key="heart_ecg"))
            slope_options = ["Upsloping", "Flat", "Downsloping"]
            slope = slope_options.index(st.selectbox("ST Slope", slope_options, key="heart_slope"))
            exang = 1 if st.checkbox("Exercise Induced Angina", key="heart_exang") else 0

        fbs = 1 if st.checkbox("Fasting Blood Sugar > 120 mg/dL", key="heart_fbs") else 0

        if centered_action_button("Run Heart Screening", key="heart_predict"):
            prediction = MODELS["heart"].predict(
                [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]]
            )
            is_risk = int(prediction[0]) == 1

            if is_risk:
                result_card(True, "Potential Heart Disease Risk Detected", "Please schedule a professional cardiac evaluation.")
                image_if_exists("positive.jpg", "Screening outcome")
            else:
                result_card(False, "No Significant Heart Risk Detected", "Continue preventive care and periodic health checks.")
                image_if_exists("negative.jpg", "Screening outcome")

            if name:
                st.info(f"Result prepared for {name}.")

    with right:
        image_if_exists("heart2.jpg", "Heart risk visual", compact=True)
        st.caption("Tip: Risk screening is probabilistic and not a final diagnosis.")


elif selected == "Lung Cancer Prediction":
    hero(
        "Respira Checkpoint",
        "Assess lung cancer risk signals from lifestyle and symptom indicators.",
        "Lung Module",
    )
    kpi_strip([
        ("Features", "15"),
        ("Focus", "Respiratory Risk"),
        ("Output", "YES / NO Risk Flag"),
    ])

    try:
        lung_data = pd.read_csv(BASE_DIR / "data/lung_cancer.csv")
        lung_data["GENDER"] = lung_data["GENDER"].map({"M": "Male", "F": "Female"})
    except FileNotFoundError:
        st.error("Missing file: data/lung_cancer.csv")
        st.stop()

    left, right = st.columns([1.35, 0.72])
    with left:
        name = st.text_input("Patient name", placeholder="John Doe", key="lung_name")

        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", lung_data["GENDER"].dropna().unique(), key="lung_gender")
            yellow_fingers = st.selectbox("Yellow Fingers", ["NO", "YES"], key="lung_yf")
            chronic_disease = st.selectbox("Chronic Disease", ["NO", "YES"], key="lung_cd")
            wheezing = st.selectbox("Wheezing", ["NO", "YES"], key="lung_wheezing")
            shortness_breath = st.selectbox("Shortness of Breath", ["NO", "YES"], key="lung_sob")

        with col2:
            age = st.number_input("Age", min_value=1, max_value=120, value=40, key="lung_age")
            anxiety = st.selectbox("Anxiety", ["NO", "YES"], key="lung_anxiety")
            fatigue = st.selectbox("Fatigue", ["NO", "YES"], key="lung_fatigue")
            alcohol = st.selectbox("Alcohol Consuming", ["NO", "YES"], key="lung_alcohol")
            swallowing_difficulty = st.selectbox("Swallowing Difficulty", ["NO", "YES"], key="lung_sd")

        with col3:
            smoking = st.selectbox("Smoking", ["NO", "YES"], key="lung_smoking")
            peer_pressure = st.selectbox("Peer Pressure", ["NO", "YES"], key="lung_pp")
            allergy = st.selectbox("Allergy", ["NO", "YES"], key="lung_allergy")
            coughing = st.selectbox("Coughing", ["NO", "YES"], key="lung_coughing")
            chest_pain = st.selectbox("Chest Pain", ["NO", "YES"], key="lung_cp")

        if centered_action_button("Run Lung Screening", key="lung_predict"):
            user_data = pd.DataFrame(
                {
                    "GENDER": [gender],
                    "AGE": [age],
                    "SMOKING": [smoking],
                    "YELLOW_FINGERS": [yellow_fingers],
                    "ANXIETY": [anxiety],
                    "PEER_PRESSURE": [peer_pressure],
                    "CHRONICDISEASE": [chronic_disease],
                    "FATIGUE": [fatigue],
                    "ALLERGY": [allergy],
                    "WHEEZING": [wheezing],
                    "ALCOHOLCONSUMING": [alcohol],
                    "COUGHING": [coughing],
                    "SHORTNESSOFBREATH": [shortness_breath],
                    "SWALLOWINGDIFFICULTY": [swallowing_difficulty],
                    "CHESTPAIN": [chest_pain],
                }
            )

            user_data.replace({"NO": 1, "YES": 2}, inplace=True)
            user_data.columns = user_data.columns.str.strip()
            numeric_columns = [
                "AGE",
                "FATIGUE",
                "ALLERGY",
                "ALCOHOLCONSUMING",
                "COUGHING",
                "SHORTNESSOFBREATH",
            ]
            user_data[numeric_columns] = user_data[numeric_columns].apply(pd.to_numeric, errors="coerce")

            prediction = MODELS["lung"].predict(user_data)
            is_risk = str(prediction[0]).upper() == "YES"

            if is_risk:
                result_card(True, "Potential Lung Cancer Risk Detected", "Please consult a pulmonologist for detailed diagnostics.")
                image_if_exists("positive.jpg", "Screening outcome")
            else:
                result_card(False, "No Significant Lung Cancer Risk Detected", "Continue healthy habits and regular screenings.")
                image_if_exists("negative.jpg", "Screening outcome")

            if name:
                st.info(f"Result prepared for {name}.")

    with right:
        image_if_exists("h.png", "Lung screening visual", compact=True)
        st.caption("Tip: Smoking status and breathing symptoms strongly influence this model.")


elif selected == "Parkinson Prediction":
    hero(
        "Neuro Motion Lens",
        "Estimate Parkinson risk using phonation and voice-frequency features.",
        "Parkinson Module",
    )
    kpi_strip([
        ("Features", "22"),
        ("Focus", "Voice Biomarkers"),
        ("Model", "Binary Classifier"),
    ])

    left, right = st.columns([1.35, 0.72])
    with left:
        name = st.text_input("Patient name", placeholder="John Doe", key="parkinson_name")
        cols = st.columns(3)

        with cols[0]:
            mdvp_fo = st.number_input("MDVP:Fo(Hz)", value=119.0, key="pk_fo")
            mdvp_jitter_pct = st.number_input("MDVP:Jitter(%)", value=0.01, format="%.5f", key="pk_jp")
            mdvp_ppq = st.number_input("MDVP:PPQ", value=0.005, format="%.5f", key="pk_ppq")
            mdvp_shimmer = st.number_input("MDVP:Shimmer", value=0.03, format="%.5f", key="pk_sh")
            shimmer_apq5 = st.number_input("Shimmer:APQ5", value=0.03, format="%.5f", key="pk_apq5")
            nhr = st.number_input("NHR", value=0.02, format="%.5f", key="pk_nhr")
            spread1 = st.number_input("spread1", value=-5.0, format="%.5f", key="pk_s1")
            ppe = st.number_input("PPE", value=0.2, format="%.5f", key="pk_ppe")

        with cols[1]:
            mdvp_fhi = st.number_input("MDVP:Fhi(Hz)", value=157.0, key="pk_fhi")
            mdvp_jitter_abs = st.number_input("MDVP:Jitter(Abs)", value=0.00008, format="%.6f", key="pk_ja")
            jitter_ddp = st.number_input("Jitter:DDP", value=0.02, format="%.5f", key="pk_ddp")
            mdvp_shimmer_db = st.number_input("MDVP:Shimmer(dB)", value=0.28, key="pk_shdb")
            mdvp_apq = st.number_input("MDVP:APQ", value=0.03, format="%.5f", key="pk_mapq")
            hnr = st.number_input("HNR", value=21.0, key="pk_hnr")
            spread2 = st.number_input("spread2", value=0.2, format="%.5f", key="pk_s2")

        with cols[2]:
            mdvp_flo = st.number_input("MDVP:Flo(Hz)", value=90.0, key="pk_flo")
            mdvp_rap = st.number_input("MDVP:RAP", value=0.006, format="%.5f", key="pk_rap")
            shimmer_apq3 = st.number_input("Shimmer:APQ3", value=0.02, format="%.5f", key="pk_apq3")
            shimmer_dda = st.number_input("Shimmer:DDA", value=0.06, format="%.5f", key="pk_dda")
            rpde = st.number_input("RPDE", value=0.5, format="%.5f", key="pk_rpde")
            dfa = st.number_input("DFA", value=0.7, format="%.5f", key="pk_dfa")
            d2 = st.number_input("D2", value=2.3, format="%.5f", key="pk_d2")

        if centered_action_button("Run Parkinson Screening", key="parkinson_predict"):
            data = [[
                mdvp_fo, mdvp_fhi, mdvp_flo, mdvp_jitter_pct, mdvp_jitter_abs,
                mdvp_rap, mdvp_ppq, jitter_ddp, mdvp_shimmer, mdvp_shimmer_db,
                shimmer_apq3, shimmer_apq5, mdvp_apq, shimmer_dda, nhr, hnr,
                rpde, dfa, spread1, spread2, d2, ppe,
            ]]
            prediction = MODELS["parkinson"].predict(data)
            is_risk = int(prediction[0]) == 1

            if is_risk:
                result_card(True, "Potential Parkinson Risk Detected", "Please consult a neurologist for clinical evaluation.")
                image_if_exists("positive.jpg", "Screening outcome")
            else:
                result_card(False, "No Significant Parkinson Risk Detected", "Continue regular health monitoring.")
                image_if_exists("negative.jpg", "Screening outcome")

            if name:
                st.info(f"Result prepared for {name}.")

    with right:
        image_if_exists("p1.jpg", "Parkinson screening visual", compact=True)
        st.caption("Tip: Use measured voice metrics for better screening quality.")


elif selected == "Liver Prediction":
    hero(
        "Hepatic Health Gauge",
        "Estimate liver disease risk from bilirubin and liver enzyme markers.",
        "Liver Module",
    )
    kpi_strip([
        ("Features", "10"),
        ("Focus", "Liver Function"),
        ("Model", "Binary Classifier"),
    ])

    left, right = st.columns([1.3, 0.75])
    with left:
        name = st.text_input("Patient name", placeholder="John Doe", key="liver_name")
        c1, c2, c3 = st.columns(3)

        with c1:
            sex_label = st.selectbox("Gender", ["Male", "Female"], key="liver_sex")
            sex = 0 if sex_label == "Male" else 1
            direct_bilirubin = st.number_input("Direct Bilirubin", value=0.8, key="liver_db")
            ast = st.number_input("Aspartate Aminotransferase", value=35.0, key="liver_ast")
            agr = st.number_input("Albumin/Globulin Ratio", value=1.1, key="liver_agr")

        with c2:
            age = st.number_input("Age", min_value=1, max_value=120, value=45, key="liver_age")
            alkp = st.number_input("Alkaline Phosphotase", value=180.0, key="liver_alkp")
            total_proteins = st.number_input("Total Proteins", value=6.9, key="liver_tp")

        with c3:
            total_bilirubin = st.number_input("Total Bilirubin", value=1.2, key="liver_tb")
            alt = st.number_input("Alamine Aminotransferase", value=38.0, key="liver_alt")
            albumin = st.number_input("Albumin", value=3.5, key="liver_alb")

        if centered_action_button("Run Liver Screening", key="liver_predict"):
            data = [[sex, age, total_bilirubin, direct_bilirubin, alkp, alt, ast, total_proteins, albumin, agr]]
            prediction = MODELS["liver"].predict(data)
            is_risk = int(prediction[0]) == 1

            if is_risk:
                result_card(True, "Potential Liver Disease Risk Detected", "Please consult a hepatology specialist.")
                image_if_exists("positive.jpg", "Screening outcome")
            else:
                result_card(False, "No Significant Liver Risk Detected", "Maintain healthy nutrition and periodic tests.")
                image_if_exists("negative.jpg", "Screening outcome")

            if name:
                st.info(f"Result prepared for {name}.")

    with right:
        image_if_exists("liver.jpg", "Liver screening visual", compact=True)
        st.caption("Tip: Values should come from recent lab reports.")


elif selected == "Hepatitis Prediction":
    hero(
        "Hepatitis Insight",
        "Evaluate hepatitis risk using blood chemistry and protein indicators.",
        "Hepatitis Module",
    )
    kpi_strip([
        ("Features", "12"),
        ("Focus", "Blood Chemistry"),
        ("Model", "Binary Classifier"),
    ])

    left, right = st.columns([1.3, 0.75])
    with left:
        name = st.text_input("Patient name", placeholder="John Doe", key="hepatitis_name")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45, key="hep_age")
            alp = st.number_input("ALP", value=180.0, key="hep_alp")
            che = st.number_input("CHE", value=6.0, key="hep_che")
            ggt = st.number_input("GGT", value=35.0, key="hep_ggt")

        with c2:
            sex_txt = st.selectbox("Gender", ["Male", "Female"], key="hep_sex")
            sex = 1 if sex_txt == "Male" else 2
            alt = st.number_input("ALT", value=35.0, key="hep_alt")
            chol = st.number_input("CHOL", value=5.0, key="hep_chol")
            prot = st.number_input("PROT", value=70.0, key="hep_prot")

        with c3:
            alb = st.number_input("ALB", value=41.0, key="hep_alb")
            ast = st.number_input("AST", value=30.0, key="hep_ast")
            crea = st.number_input("CREA", value=80.0, key="hep_crea")
            bil = st.number_input("BIL", value=12.0, key="hep_bil")

        if centered_action_button("Run Hepatitis Screening", key="hepatitis_predict"):
            user_data = pd.DataFrame({
                "Age": [age],
                "Sex": [sex],
                "ALB": [alb],
                "ALP": [alp],
                "ALT": [alt],
                "AST": [ast],
                "BIL": [bil],
                "CHE": [che],
                "CHOL": [chol],
                "CREA": [crea],
                "GGT": [ggt],
                "PROT": [prot],
            })
            prediction = MODELS["hepatitis"].predict(user_data)
            is_risk = int(prediction[0]) == 1

            if is_risk:
                result_card(True, "Potential Hepatitis Risk Detected", "Please consult a liver specialist and confirm with tests.")
                image_if_exists("positive.jpg", "Screening outcome")
            else:
                result_card(False, "No Significant Hepatitis Risk Detected", "Continue healthy habits and follow-up testing.")
                image_if_exists("negative.jpg", "Screening outcome")

            if name:
                st.info(f"Result prepared for {name}.")

    with right:
        image_if_exists("h.png", "Hepatitis screening visual", compact=True)
        st.caption("Tip: Use latest chemistry panel for reliable screening results.")


elif selected == "Chronic Kidney Prediction":
    hero(
        "Renal Risk Grid",
        "Assess chronic kidney disease risk using renal, hematology, and symptom markers.",
        "Kidney Module",
    )
    kpi_strip([
        ("Features", "24"),
        ("Focus", "Renal Health"),
        ("Model", "Binary Classifier"),
    ])

    name = st.text_input("Patient name", placeholder="John Doe", key="kidney_name")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.slider("Age", 1, 100, 35, key="kd_age")
        al = st.slider("Albumin", 0, 5, 1, key="kd_al")
        pc = 1 if st.selectbox("Pus Cells", ["Normal", "Abnormal"], key="kd_pc") == "Normal" else 0
        bgr = st.slider("Blood Glucose Random", 50, 300, 120, key="kd_bgr")
        sod = st.slider("Sodium", 100, 180, 140, key="kd_sod")
        pcv = st.slider("Packed Cell Volume", 20, 60, 40, key="kd_pcv")
        htn = 1 if st.selectbox("Hypertension", ["Yes", "No"], key="kd_htn") == "Yes" else 0
        appet = 1 if st.selectbox("Appetite", ["Good", "Poor"], key="kd_appet") == "Good" else 0

    with c2:
        bp = st.slider("Blood Pressure", 50, 200, 120, key="kd_bp")
        su = st.slider("Sugar", 0, 5, 0, key="kd_su")
        pcc = 1 if st.selectbox("Pus Cell Clumps", ["Present", "Not Present"], key="kd_pcc") == "Present" else 0
        bu = st.slider("Blood Urea", 10, 250, 60, key="kd_bu")
        pot = st.slider("Potassium", 2, 8, 4, key="kd_pot")
        wc = st.slider("White Blood Cell Count", 2000, 20000, 9000, key="kd_wc")
        dm = 1 if st.selectbox("Diabetes Mellitus", ["Yes", "No"], key="kd_dm") == "Yes" else 0
        pe = 1 if st.selectbox("Pedal Edema", ["Yes", "No"], key="kd_pe") == "Yes" else 0

    with c3:
        sg = st.slider("Specific Gravity x100", 100, 105, 102, key="kd_sg_raw")
        sg = sg / 100.0
        rbc = 1 if st.selectbox("Red Blood Cells", ["Normal", "Abnormal"], key="kd_rbc") == "Normal" else 0
        ba = 1 if st.selectbox("Bacteria", ["Present", "Not Present"], key="kd_ba") == "Present" else 0
        sc = st.slider("Serum Creatinine", 0.0, 10.0, 1.2, key="kd_sc")
        hemo = st.slider("Hemoglobin", 3.0, 18.0, 12.0, key="kd_hemo")
        rc = st.slider("Red Blood Cell Count", 2.0, 8.0, 4.5, key="kd_rc")
        cad = 1 if st.selectbox("Coronary Artery Disease", ["Yes", "No"], key="kd_cad") == "Yes" else 0
        ane = 1 if st.selectbox("Anemia", ["Yes", "No"], key="kd_ane") == "Yes" else 0

    if centered_action_button("Run Kidney Screening", key="kidney_predict"):
        user_input = pd.DataFrame({
            "age": [age],
            "bp": [bp],
            "sg": [sg],
            "al": [al],
            "su": [su],
            "rbc": [rbc],
            "pc": [pc],
            "pcc": [pcc],
            "ba": [ba],
            "bgr": [bgr],
            "bu": [bu],
            "sc": [sc],
            "sod": [sod],
            "pot": [pot],
            "hemo": [hemo],
            "pcv": [pcv],
            "wc": [wc],
            "rc": [rc],
            "htn": [htn],
            "dm": [dm],
            "cad": [cad],
            "appet": [appet],
            "pe": [pe],
            "ane": [ane],
        })

        prediction = MODELS["chronic_kidney"].predict(user_input)
        is_risk = int(prediction[0]) == 1

        if is_risk:
            result_card(True, "Potential Chronic Kidney Risk Detected", "Please consult a nephrologist for full evaluation.")
            image_if_exists("positive.jpg", "Screening outcome")
        else:
            result_card(False, "No Significant Chronic Kidney Risk Detected", "Maintain hydration and regular renal tests.")
            image_if_exists("negative.jpg", "Screening outcome")

        if name:
            st.info(f"Result prepared for {name}.")


elif selected == "Breast Cancer Prediction":
    hero(
        "Onco Precision Panel",
        "Assess breast cancer risk using the standard 30-cell morphology features.",
        "Breast Cancer Module",
    )
    kpi_strip([
        ("Features", "30"),
        ("Focus", "Tumor Morphology"),
        ("Model", "Binary Classifier"),
    ])

    name = st.text_input("Patient name", placeholder="John Doe", key="breast_name")
    c1, c2, c3 = st.columns(3)

    with c1:
        radius_mean = st.slider("Radius Mean", 6.0, 30.0, 15.0, key="bc_rm")
        texture_mean = st.slider("Texture Mean", 9.0, 40.0, 20.0, key="bc_tm")
        perimeter_mean = st.slider("Perimeter Mean", 43.0, 190.0, 90.0, key="bc_pm")
        fractal_dimension_mean = st.slider("Fractal Dimension Mean", 0.01, 0.1, 0.05, key="bc_fdm")
        radius_se = st.slider("Radius SE", 0.1, 3.0, 1.0, key="bc_rse")
        texture_se = st.slider("Texture SE", 0.2, 2.0, 1.0, key="bc_tse")
        concavity_worst = st.slider("Concavity Worst", 0.0, 0.8, 0.4, key="bc_cw")
        concave_points_worst = st.slider("Concave Points Worst", 0.0, 0.2, 0.1, key="bc_cpw")
        symmetry_worst = st.slider("Symmetry Worst", 0.1, 1.0, 0.5, key="bc_sw")
        fractal_dimension_worst = st.slider("Fractal Dimension Worst", 0.01, 0.2, 0.1, key="bc_fdw")

    with c2:
        area_mean = st.slider("Area Mean", 143.0, 2501.0, 750.0, key="bc_am")
        smoothness_mean = st.slider("Smoothness Mean", 0.05, 0.25, 0.1, key="bc_sm")
        compactness_mean = st.slider("Compactness Mean", 0.02, 0.3, 0.15, key="bc_cm")
        perimeter_se = st.slider("Perimeter SE", 1.0, 30.0, 10.0, key="bc_pse")
        area_se = st.slider("Area SE", 6.0, 500.0, 150.0, key="bc_ase")
        smoothness_se = st.slider("Smoothness SE", 0.001, 0.03, 0.01, key="bc_sse")
        compactness_se = st.slider("Compactness SE", 0.002, 0.2, 0.1, key="bc_cse")
        concavity_se = st.slider("Concavity SE", 0.0, 0.05, 0.02, key="bc_conse")
        concave_points_se = st.slider("Concave Points SE", 0.0, 0.03, 0.01, key="bc_cpse")
        symmetry_se = st.slider("Symmetry SE", 0.1, 1.0, 0.5, key="bc_syse")

    with c3:
        concavity_mean = st.slider("Concavity Mean", 0.0, 0.5, 0.2, key="bc_conm")
        concave_points_mean = st.slider("Concave Points Mean", 0.0, 0.2, 0.1, key="bc_cpm")
        symmetry_mean = st.slider("Symmetry Mean", 0.1, 1.0, 0.5, key="bc_symm")
        fractal_dimension_se = st.slider("Fractal Dimension SE", 0.01, 0.1, 0.05, key="bc_fdse")
        radius_worst = st.slider("Radius Worst", 7.0, 40.0, 20.0, key="bc_rw")
        texture_worst = st.slider("Texture Worst", 12.0, 50.0, 25.0, key="bc_tw")
        perimeter_worst = st.slider("Perimeter Worst", 50.0, 250.0, 120.0, key="bc_pw")
        area_worst = st.slider("Area Worst", 185.0, 4250.0, 1500.0, key="bc_aw")
        smoothness_worst = st.slider("Smoothness Worst", 0.07, 0.3, 0.15, key="bc_smw")
        compactness_worst = st.slider("Compactness Worst", 0.03, 0.6, 0.3, key="bc_cw2")

    if centered_action_button("Run Breast Cancer Screening", key="breast_predict"):
        user_input = pd.DataFrame({
            "radius_mean": [radius_mean],
            "texture_mean": [texture_mean],
            "perimeter_mean": [perimeter_mean],
            "area_mean": [area_mean],
            "smoothness_mean": [smoothness_mean],
            "compactness_mean": [compactness_mean],
            "concavity_mean": [concavity_mean],
            "concave points_mean": [concave_points_mean],
            "symmetry_mean": [symmetry_mean],
            "fractal_dimension_mean": [fractal_dimension_mean],
            "radius_se": [radius_se],
            "texture_se": [texture_se],
            "perimeter_se": [perimeter_se],
            "area_se": [area_se],
            "smoothness_se": [smoothness_se],
            "compactness_se": [compactness_se],
            "concavity_se": [concavity_se],
            "concave points_se": [concave_points_se],
            "symmetry_se": [symmetry_se],
            "fractal_dimension_se": [fractal_dimension_se],
            "radius_worst": [radius_worst],
            "texture_worst": [texture_worst],
            "perimeter_worst": [perimeter_worst],
            "area_worst": [area_worst],
            "smoothness_worst": [smoothness_worst],
            "compactness_worst": [compactness_worst],
            "concavity_worst": [concavity_worst],
            "concave points_worst": [concave_points_worst],
            "symmetry_worst": [symmetry_worst],
            "fractal_dimension_worst": [fractal_dimension_worst],
        })

        prediction = MODELS["breast"].predict(user_input)
        is_risk = int(prediction[0]) == 1

        if is_risk:
            result_card(True, "Potential Breast Cancer Risk Detected", "Please consult an oncologist for confirmatory diagnostics.")
            image_if_exists("positive.jpg", "Screening outcome")
        else:
            result_card(False, "No Significant Breast Cancer Risk Detected", "Maintain regular preventive checkups.")
            image_if_exists("negative.jpg", "Screening outcome")

        if name:
            st.info(f"Result prepared for {name}.")


show_disclaimer()
