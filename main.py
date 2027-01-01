# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

print("Libraries imported successfully!")

# Load European Banking Dataset

import pandas as pd

file_path = "data/raw/European_Bank.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print(df.head())

# Dataset Information

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

# Check Duplicate Records

duplicate_count = df.duplicated().sum()

print("Total Duplicate Records:", duplicate_count)
# Churn Distribution Analysis

churn_counts = df["Exited"].value_counts()

print("Churn Distribution:")
print(churn_counts)

print("\nChurn Percentage:")
print(df["Exited"].value_counts(normalize=True) * 100)
# Overall Churn Rate

total_customers = len(df)

churned_customers = df["Exited"].sum()

churn_rate = (churned_customers / total_customers) * 100

print("\nOverall Churn Rate:", round(churn_rate, 2), "%")
print("Total Customers:", total_customers)
print("Customers Lost:", churned_customers)
print("Customers Retained:", total_customers - churned_customers)

# Geography-wise Churn Analysis

geo_churn = df.groupby("Geography")["Exited"].mean() * 100

print("\nGeography-wise Churn Rate:")
print(geo_churn.round(2))

# Age-wise Churn Analysis

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 25, 35, 45, 55, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "55+"]
)

age_churn = df.groupby("Age_Group", observed=False)["Exited"].mean() * 100

print("\nAge-wise Churn Rate:")
print(age_churn.round(2))

# Gender-wise Churn Analysis

gender_churn = df.groupby("Gender")["Exited"].mean() * 100

print("\nGender-wise Churn Rate:")
print(gender_churn.round(2))

# Tenure-wise Churn Analysis

df["Tenure_Group"] = pd.cut(
    df["Tenure"],
    bins=[-1, 2, 5, 8, 10],
    labels=["0-2 Years", "3-5 Years", "6-8 Years", "9-10 Years"]
)

tenure_churn = df.groupby(
    "Tenure_Group", observed=False
)["Exited"].mean() * 100

print("\nTenure-wise Churn Rate:")
print(tenure_churn.round(2))

# High-Value Customer Churn Analysis

high_value = df[df["Balance"] > 100000]

high_value_churn = high_value["Exited"].mean() * 100

print("\nHigh-Value Customer Analysis:")
print("Total High-Value Customers:", len(high_value))
print("High-Value Churn Rate:", round(high_value_churn, 2), "%")
print("High-Value Customers Lost:", high_value["Exited"].sum())

df.to_csv("data/processed/cleaned_banking_data.csv", index=False)

print("\nCleaned data saved successfully!")
