import pandas as pd
import numpy as np
from joblib import load

# Load full dataset (4920 medical records)
dataset = pd.read_csv("dataset/training_data.csv")

# Remove junk Excel columns like "Unnamed: 133"
dataset = dataset.loc[:, ~dataset.columns.str.contains("^Unnamed")]

# Convert all symptom columns to numeric (0/1)
for col in dataset.columns:
    if col != "prognosis":
        dataset[col] = pd.to_numeric(dataset[col], errors="coerce").fillna(0)

# Separate features and disease
X = dataset.drop(columns=["prognosis"])
y = dataset["prognosis"]

# Find most important symptoms based on frequency
symptom_importance = X.sum(axis=0).sort_values(ascending=False)

# Select top 15 most informative symptoms
top_symptoms = list(symptom_importance.head(15).index)

# Load trained model
clf = load("./saved_model/decision_tree.joblib")

print("\n🩺 AI Disease Prediction System")
print("Trained on", len(dataset), "real medical records")
print("Smart Triage Mode (Only important symptoms asked)\n")

user_input = {}

# Ask only important symptoms
for symptom in top_symptoms:
    ans = input(f"Do you have {symptom.replace('_',' ')}? (y/n): ").lower()
    user_input[symptom] = 1 if ans == 'y' else 0

# Set remaining symptoms to 0
for col in X.columns:
    if col not in user_input:
        user_input[col] = 0

# Create input DataFrame
df_test = pd.DataFrame([user_input])

# Ensure same column order as training data
df_test = df_test[X.columns]

# Predict probabilities
proba = clf.predict_proba(df_test)[0]
diseases = clf.classes_

# Get top 3 predictions
top_indices = np.argsort(proba)[-3:][::-1]

print("\n🧾 AI Diagnosis Result (Top 3):")
for i in top_indices:
    print(f"{diseases[i]}  -->  {round(proba[i]*100,2)}%")
