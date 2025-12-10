# -------------------------------------------------------
# CREDIT CARD FRAUD DETECTION – Complete Python Project
# -------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# -----------------------------
# 1. LOAD THE DATASET
# -----------------------------
df = pd.read_csv("creditcard.csv")   # change filename if needed
print(df.head())

# -----------------------------
# 2. FEATURE AND TARGET SPLIT
# -----------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# -----------------------------
# 3. NORMALIZATION (Standard Scaling)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4. TRAIN-TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 5. HANDLE CLASS IMBALANCE USING SMOTE
# -----------------------------
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", sum(y_train == 1))
print("After SMOTE:", sum(y_train_resampled == 1))

# -----------------------------
# 6. TRAIN MODEL (Random Forest)
# -----------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_resampled, y_train_resampled)

# -----------------------------
# 7. PREDICT
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 8. EVALUATE MODEL
# -----------------------------
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
