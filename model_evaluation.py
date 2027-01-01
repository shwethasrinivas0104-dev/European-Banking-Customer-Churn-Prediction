import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load cleaned data
df = pd.read_csv("data/processed/cleaned_banking_data.csv")

# Remove unnecessary columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"], errors="ignore")

# Separate features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load trained model
model = joblib.load("models/churn_prediction_model.pkl")

# Predict
predictions = model.predict(X_test)

# Evaluation
print("MODEL EVALUATION")
print("----------------")
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))
