import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="SwasthAI",
    page_icon="🏥",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("diabetes_model.pkl")
    return model

model = load_model()

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("🏥 SwasthAI")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Diabetes Prediction", "Sustainability", "About"]
)

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "Home":

    st.title("🏥 SwasthAI")
    st.subheader("AI-Powered Sustainable Healthcare Dashboard")

    st.markdown("""
    ### Project Objective

    SwasthAI aims to improve preventive healthcare using Artificial Intelligence.

    ### Features
    - Diabetes Risk Prediction
    - Early Healthcare Insights
    - Sustainable Healthcare Support
    - Responsible AI Practices

    ### SDG Alignment
    🎯 SDG 3: Good Health and Well-being
    """)

# -----------------------------
# DIABETES PREDICTION PAGE
# -----------------------------
elif page == "Diabetes Prediction":

    st.title("🩺 Diabetes Risk Prediction")

    st.write("Enter the patient's details below:")

    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=0
    )

    glucose = st.number_input(
        "Glucose Level",
        min_value=0,
        max_value=300,
        value=120
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0,
        max_value=200,
        value=70
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0,
        max_value=100,
        value=20
    )

    insulin = st.number_input(
        "Insulin",
        min_value=0,
        max_value=900,
        value=80
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=70.0,
        value=25.0
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=5.0,
        value=0.5
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )

    if st.button("Predict Diabetes Risk"):

        input_data = pd.DataFrame(
            [[
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                diabetes_pedigree,
                age
            ]],
            columns=[
                "Pregnancies",
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI",
                "DiabetesPedigreeFunction",
                "Age"
            ]
        )

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                f"⚠️ High Risk of Diabetes\n\n"
                f"Risk Probability: {probability:.2%}"
            )
        else:
            st.success(
                f"✅ Low Risk of Diabetes\n\n"
                f"Risk Probability: {probability:.2%}"
            )

        st.info(
            "This tool is designed for educational purposes "
            "and should not replace professional medical advice."
        )

# -----------------------------
# SUSTAINABILITY PAGE
# -----------------------------
elif page == "Sustainability":

    st.title("🌍 Sustainability Impact")

    st.markdown("""
    ## How SwasthAI Supports Sustainability

    ### Social Impact
    - Promotes early disease detection
    - Improves health awareness
    - Encourages preventive healthcare

    ### Economic Impact
    - Reduces healthcare costs
    - Minimizes unnecessary hospital visits

    ### SDG Alignment
    🎯 SDG 3: Good Health and Well-being

    Sustainable healthcare systems focus on prevention,
    accessibility, and efficient use of healthcare resources.
    """)

# -----------------------------
# ABOUT PAGE
# -----------------------------
elif page == "About":

    st.title("ℹ️ About SwasthAI")

    st.markdown("""
    ### Project Title
    SwasthAI: AI-Powered Sustainable Healthcare Dashboard

    ### Developed For
    1M1B – IBM SkillsBuild AI for Sustainability Internship

    ### Technologies Used
    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - Joblib

    ### Responsible AI Principles
    - Fairness
    - Transparency
    - Privacy
    - Human Oversight
    """)

    st.warning(
        "This application provides decision support only. "
        "Healthcare professionals should make final diagnoses."
    )