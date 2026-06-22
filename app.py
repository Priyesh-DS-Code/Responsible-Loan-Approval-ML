import streamlit as st
import pandas as pd
import numpy as np
import joblib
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


model = joblib.load("artifacts/voting_classifier.pkl")


st.title("Loan Approval Predictor")
st.write("Fill in the details below to check loan approval status.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 25)
    income = st.number_input("Annual Income", 0, 1000000, 50000)
    experience = st.number_input("Employment Experience", 0, 50, 2)
    credit_score = st.number_input("Credit Score", 300, 850, 650)

with col2:
    loan_amount = st.number_input("Loan Amount", 500, 500000, 10000)
    interest_rate = st.number_input("Interest Rate (%)", 1.0, 30.0, 10.0)
    loan_percent_income = st.number_input("Loan Percent Income", 0.0, 1.0, 0.20)
    credit_history = st.number_input("Credit History Length", 0, 50, 5)

education = st.selectbox(
    "Education",
    ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
)

gender = st.selectbox(
    "Gender",
    ["male", "female"]
)

home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT", "OWN", "MORTGAGE", "OTHER"]
)

loan_intent = st.selectbox(
    "Loan Purpose",
    [
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION"
    ]
)

previous_default = st.selectbox(
    "Previous Loan Default",
    ["Yes", "No"]
)


if st.button("Predict"):

    data = pd.DataFrame({
        "person_age": [age],
        "person_gender": [gender],
        "person_education": [education],
        "person_income": [income],
        "person_emp_exp": [experience],
        "person_home_ownership": [home_ownership],
        "loan_amnt": [loan_amount],
        "loan_intent": [loan_intent],
        "loan_int_rate": [interest_rate],
        "loan_percent_income": [loan_percent_income],
        "cb_person_cred_hist_length": [credit_history],
        "credit_score": [credit_score],
        "previous_loan_defaults_on_file": [previous_default], 
    })

    prediction = model.predict(data)[0]

    if prediction == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")