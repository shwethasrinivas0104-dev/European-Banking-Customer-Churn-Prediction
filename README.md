# European Banking Customer Churn Prediction

## 1. Project Overview

This project uses machine learning to predict customer churn in a European bank.

Customer churn means customers leaving the bank or closing their accounts.

The main goal is to identify customers who may leave and help the bank improve customer retention.

## 2. Project Objectives

- Analyze customer banking data.
- Identify factors related to customer churn.
- Visualize customer churn patterns.
- Build a machine learning model to predict churn.
- Develop an interactive dashboard for customer churn prediction.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 4. Data Analysis

The project includes analysis of:

- Gender-wise churn
- Age-wise churn
- Geography-wise churn
- Tenure-wise churn
- Credit score-wise churn
- Balance-wise churn
- Product-wise churn
- Activity-wise churn
- Salary-wise churn
- Credit card-wise churn

## 5. Machine Learning Model

Algorithm: Random Forest Classifier

The model is trained to predict whether a customer is likely to leave the bank.

Model Accuracy: 83.65%

The model is also evaluated using precision, recall, F1-score and a confusion matrix.

## 6. Interactive Dashboard

The Streamlit dashboard provides:

- Customer churn distribution
- Customer information
- Churn analysis charts
- Customer churn prediction
- Churn probability

## 7. How to Run the Project

Install the required libraries:

```bash
python -m pip install -r requirements.txt
streamlit run dashboard/app.py

## 8. Conclusion

This project uses machine learning to identify customers who may leave the bank. The interactive dashboard helps users understand customer churn patterns and predict churn risk. These insights can help banks improve customer retention.
