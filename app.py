import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class EducationGrouper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X = np.array(X, dtype=object).copy()
        X[np.isin(X, ["Master", "Doctorate"])] = "Master&Doctorate"
        return X

    def get_feature_names_out(self, input_features=None):
        return input_features

@st.cache_resource
def load_model():
    return joblib.load("artifacts/voting_classifier.pkl")

model = load_model()

st.set_page_config(page_title="LoanSense", page_icon="💰", layout="centered")

st.markdown("""
<style>
    #MainMenu, header, footer {visibility: hidden;}

    .stApp {
        background: #f5f5f5;
        color: #111111;
    }

    .app-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #111111;
        margin: -6rem 0 0.4rem 0;
        font-family: 'Helvetica Neue', Arial, sans-serif;
        text-align: center;
    }

    .app-subtitle {
        font-size: 0.9rem;
        color: #6b7280;
        margin-bottom: 1.8rem;
        text-align: center;
    }
            
    div[data-testid="stVerticalBlock"] div[data-testid="stVerticalBlock"] {
        background: #ffffff;
        border-radius: 16px;
        padding: 1.5rem !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.07);
    }

    div[data-testid="stNumberInput"] input {
        background: #ffffff !important;
        border: 1.5px solid #d1d5db !important;
        border-radius: 8px !important;
        color: #111111 !important;
        font-size: 0.95rem !important;
        padding: 0.6rem 0.8rem !important;
    }
    div[data-testid="stNumberInput"] input:focus {
        border-color: #007bff !important;
        box-shadow: none !important;
    }

    div[data-testid="stNumberInput"] button {
        background: #ffffff !important;
        border: 1.5px solid #d1d5db !important;
        color: #111111 !important;
    }
    div[data-testid="stNumberInput"] button:hover {
        background: #f3f4f6 !important;
        color: #000000 !important;
    }

    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label {
        color: #111111 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }

    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1.5px solid #d1d5db !important;
        border-radius: 8px !important;
        color: #111111 !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
        color: #111111 !important;
        background: #ffffff !important;
    }
    div[data-baseweb="popover"] * {
        background-color: #ffffff !important;
        color: #111111 !important;
    }

    div[data-baseweb="popover"] ul li:hover {
        background-color: #f3f4f6 !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background: #f3f4f6 !important;
    }

    div.stButton {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
        margin-top: 1rem;
    }

    div[data-testid="stVerticalBlock"] div[data-testid="stVerticalBlock"] div.stButton {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
        margin-top: 1rem !important;
    }

    div[data-testid="stVerticalBlock"] div[data-testid="stVerticalBlock"] div.stButton > button {
        background: #007bff !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 3rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        white-space: nowrap !important;
        width: auto !important;
    }

    div[data-testid="stVerticalBlock"] div[data-testid="stVerticalBlock"] div.stButton > button:hover {
        background: #0056cc !important;
        color: #ffffff !important;
        border: none !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="app-title">Loan Approval Predictor</div>', unsafe_allow_html=True)

with st.container():
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
    with col2:
        loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=10000, step=500)
    with col1:
        income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
    with col2:
        interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=10.0, step=0.5, format="%.2f")
    with col1:
        experience = st.number_input("Employment Experience (years)", min_value=0, value=2, step=1)
    with col2:
        loan_percent_income = st.number_input("Loan Percent Income", min_value=0.0, max_value=1.0, value=0.20, step=0.01, format="%.2f")
    with col1:
        credit_score = st.number_input("Credit Score (300–850)", min_value=300, max_value=850, value=650, step=10)
    with col2:
        credit_history = st.number_input("Credit History Length (years)", min_value=0, value=5, step=1)

    education = st.selectbox("Education", ["High School", "Associate", "Bachelor", "Master", "Doctorate"])
    gender = st.selectbox("Gender", ["male", "female"])
    home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    loan_intent = st.selectbox("Loan Purpose", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    previous_default = st.selectbox("Previous Loan Default", ["Yes", "No"])

    predict = st.button("Predict")

if predict:
    data = pd.DataFrame({
        "person_age": [int(age)],
        "person_gender": [gender],
        "person_education": [education],
        "person_income": [float(income)],
        "person_emp_exp": [int(experience)],
        "person_home_ownership": [home_ownership],
        "loan_amnt": [float(loan_amount)],
        "loan_intent": [loan_intent],
        "loan_int_rate": [float(interest_rate)],
        "loan_percent_income": [float(loan_percent_income)],
        "cb_person_cred_hist_length": [int(credit_history)],
        "credit_score": [int(credit_score)],
        "previous_loan_defaults_on_file": [previous_default],
    })

    prediction = model.predict(data)[0]
    if prediction == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")