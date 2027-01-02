import streamlit as st
import pandas as pd
try:
    import joblib
except ModuleNotFoundError:
    import subprocess
    import sys
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "joblib==1.4.2"
    ])
    import joblib



# Page settings
st.set_page_config(
    page_title="European Banking Churn Dashboard",
    page_icon="🏦",
    layout="wide"
)
# Professional dashboard styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
h1 {
    color: #17365d;
    font-weight: 700;
}
h2, h3 {
    color: #24476b;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce5ef;
}
</style>
""", unsafe_allow_html=True)

# Dashboard title
st.title("European Banking Customer Churn Prediction")
st.write("Machine Learning Dashboard")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/cleaned_banking_data.csv")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/churn_prediction_model.pkl")

df = load_data()
model = load_model()

# KPI calculations
total_customers = len(df)
churned_customers = int(df["Exited"].sum())
churn_rate = (churned_customers / total_customers) * 100

# Display KPIs
col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Customers Churned", churned_customers)
col3.metric("Churn Rate", f"{churn_rate:.2f}%")

# Churn distribution
st.subheader("Customer Churn Distribution")

churn_counts = df["Exited"].value_counts().rename(
    index={0: "Stayed", 1: "Churned"}
)

st.bar_chart(churn_counts)

# Geography-wise churn
st.subheader("Geography-wise Churn Rate")

geo_churn = df.groupby("Geography")["Exited"].mean() * 100
st.bar_chart(geo_churn)

# Gender-wise churn
st.subheader("Gender-wise Churn Rate")

gender_churn = df.groupby("Gender")["Exited"].mean() * 100
st.bar_chart(gender_churn)

# Age-wise churn
st.subheader("Age-wise Churn Rate")

age_churn = df.groupby("Age_Group", observed=False)["Exited"].mean() * 100
st.bar_chart(age_churn)

# Tenure-wise churn
st.subheader("Tenure-wise Churn Rate")

tenure_churn = df.groupby("Tenure_Group", observed=False)["Exited"].mean() * 100
st.bar_chart(tenure_churn)

# Customer data
st.subheader("Customer Data")
st.dataframe(df.head(10), use_container_width=True)

# Customer prediction
st.subheader("Predict Customer Churn")

st.write("Enter customer details to predict whether they may leave the bank.")

with st.form("customer_form"):

    credit_score = st.number_input("Credit Score", 300, 900, 650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 18, 100, 35)
    tenure = st.number_input("Tenure", 0, 10, 5)
    balance = st.number_input("Balance", min_value=0.0, value=50000.0)
    products = st.number_input("Number of Products", 1, 4, 1)
    credit_card = st.selectbox("Has Credit Card?", [1, 0])
    active = st.selectbox("Is Active Member?", [1, 0])
    salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

    submit = st.form_submit_button("Predict Churn")

if submit:

    # Create age group
    age_group = pd.cut(
        [age],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "55+"]
    )[0]

    # Create tenure group
    tenure_group = pd.cut(
        [tenure],
        bins=[-1, 2, 5, 8, 10],
        labels=["0-2 Years", "3-5 Years", "6-8 Years", "9-10 Years"]
    )[0]

    # Prepare customer data
    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": credit_card,
        "IsActiveMember": active,
        "EstimatedSalary": salary,
        "Age_Group": age_group,
        "Tenure_Group": tenure_group,
        "Year": 2025
    }])

    # Predict churn
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1] * 100

    # Display results
    st.info(f"Churn Probability: {probability:.2f}%")

    if prediction == 1:
        st.error("Prediction: Customer is likely to leave the bank.")
    else:
        st.success("Prediction: Customer is likely to stay with the bank.")

