import pandas as pd
import streamlit as st
import joblib

# Load model and encoder
rf = joblib.load(r"C:\ML\bank_model.joblib")
o = joblib.load(r"C:\ML\bank_encoder.joblib")

st.title("Bank Deposit Prediction App")

col1, col2, col3 = st.columns([1, 1, 1])

age = col1.number_input("Age", 18, 95, 39)
job = col2.selectbox("Job", [
    "admin.", "blue-collar", "entrepreneur", "housemaid",
    "management", "retired", "self-employed", "services",
    "student", "technician", "unemployed", "unknown"
])
marital = col3.selectbox("Marital Status", ["married", "single", "divorced"])

education = col1.selectbox("Education", ["secondary", "tertiary", "primary", "unknown"])
default = col2.selectbox("Credit in Default", ["no", "yes"])
balance = col3.number_input("Balance", -6847, 81204, 550, 100)

housing = col1.selectbox("Housing Loan", ["no", "yes"])
loan = col2.selectbox("Personal Loan", ["no", "yes"])
contact = col3.selectbox("Contact", ["cellular", "telephone", "unknown"])

day = col1.number_input("Last Contact Day", 1, 31, 15)
month = col2.selectbox("Last Contact Month", [
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec"
])
duration = col3.number_input("Call Duration (seconds)", 2, 3881, 255)

campaign = col1.number_input("Number of Contacts", 1, 63, 2)
pdays = col2.number_input("Days Since Previous Contact (-1 means not contacted)", -1, 854, -1)
previous = col3.number_input("Previous Contacts", 0, 58, 0)

poutcome = st.selectbox("Previous Campaign Outcome", ["unknown", "failure", "other", "success"])

prd = pd.DataFrame({
    "age": [age],
    "balance": [balance],
    "day": [day],
    "duration": [duration],
    "campaign": [campaign],
    "pdays": [pdays],
    "previous": [previous],
    "job": [job],
    "marital": [marital],
    "education": [education],
    "default": [default],
    "housing": [housing],
    "loan": [loan],
    "contact": [contact],
    "month": [month],
    "poutcome": [poutcome]
})

st.write(prd)

cat_cols = ["job", "marital", "education", "default",
            "housing", "loan", "contact", "month", "poutcome"]

prd_cat = prd[cat_cols]
prd_num = prd.drop(columns=cat_cols)

# Encode categorical columns
prd_data_one = o.transform(prd_cat)

# Create encoded DataFrame
prd_data_one = pd.DataFrame(
    prd_data_one,
    columns=o.get_feature_names_out(cat_cols),
    index=prd.index
)

# Combine numerical and encoded data
prd_final = pd.concat([prd_num, prd_data_one], axis=1)

# Predict deposit
b1 = st.button("Predict Deposit")

if b1:
    prediction = rf.predict(prd_final)

    if prediction[0] == "yes":
        st.title("Customer is likely to subscribe to a term deposit")
    else:
        st.title("Customer is not likely to subscribe to a term deposit")
