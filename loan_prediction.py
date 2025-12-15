# ================================
# LOAN APPROVAL PREDICTION PROJECT
# ================================

import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# LOAD DATASET (AUTO DETECT CSV)
# ------------------------------
csv_files = glob.glob("*.csv")
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV file found in this folder")

data = pd.read_csv(csv_files[0])
print(f"Loaded CSV file: {csv_files[0]}")

# ------------------------------
# HANDLE MISSING VALUES SAFELY
# ------------------------------
for col in data.columns:
    if data[col].dtype == 'object':
        mode_val = data[col].mode()[0]
        data[col] = data[col].fillna(mode_val)  # avoid inplace to fix warning
    else:
        mean_val = data[col].mean()
        data[col] = data[col].fillna(mean_val)

# ------------------------------
# ENCODE CATEGORICAL VARIABLES
# ------------------------------
le = LabelEncoder()
for col in data.select_dtypes(include='object').columns:
    data[col] = le.fit_transform(data[col])

# ------------------------------
# EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------
print("\nEDA Summary (numeric features):")
print(data.describe().T)

# Simple visualization of Loan_Status distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Loan_Status', data=data)
plt.title("Loan Approval Status Distribution (0=Rejected, 1=Approved)")
plt.show()

# ------------------------------
# FEATURES & TARGET SPLIT
# ------------------------------
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# ------------------------------
# TRAIN TEST SPLIT
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# SCALE FEATURES
# ------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# TRAIN MODELS
# ------------------------------
svm_model = SVC(random_state=42)
svm_model.fit(X_train_scaled, y_train)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)

# ------------------------------
# EVALUATE MODELS
# ------------------------------
svm_pred = svm_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test_scaled)

print("\nSVM Model Performance:")
print(f"Accuracy: {accuracy_score(y_test, svm_pred):.4f}")
print(f"Recall  : {recall_score(y_test, svm_pred):.4f}")

print("\nRandom Forest Model Performance:")
print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
print(f"Recall  : {recall_score(y_test, rf_pred):.4f}")

# ------------------------------
# SAMPLE PREDICTION & INTERPRETATION
# ------------------------------
sample_data = X.iloc[:1]
sample_scaled = scaler.transform(sample_data)
sample_pred = rf_model.predict(sample_scaled)

print("\nSample Loan Status Prediction for first applicant:")
print("Approved" if sample_pred[0] == 1 else "Rejected")
