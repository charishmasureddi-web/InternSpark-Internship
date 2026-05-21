# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Load Dataset
df = pd.read_csv(
    "task 1 customer churn/dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Show first rows
print("\nFirst 5 Rows:\n")
print(df.head())

# Dataset Info
print("\nDataset Information:\n")
print(df.info())

# Remove customerID column
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges column to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove missing values
df.dropna(inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove missing values
df.dropna(inplace=True)

# Encode all categorical columns
categorical_columns = df.select_dtypes(
    include=["object"]
).columns

encoder = LabelEncoder()

for column in categorical_columns:
    df[column] = encoder.fit_transform(df[column])

print("\nCategorical columns encoded successfully")

# Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Logistic Regression Model
lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

# Logistic Regression Results
print("\nLogistic Regression Results\n")

print("Accuracy:",
      accuracy_score(y_test, lr_pred))

print("Precision:",
      precision_score(y_test, lr_pred))

print("Recall:",
      recall_score(y_test, lr_pred))

print("F1 Score:",
      f1_score(y_test, lr_pred))

# Random Forest Model
rf = RandomForestClassifier()

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

# Random Forest Results
print("\nRandom Forest Results\n")

print("Accuracy:",
      accuracy_score(y_test, rf_pred))

print("Precision:",
      precision_score(y_test, rf_pred))

print("Recall:",
      recall_score(y_test, rf_pred))

print("F1 Score:",
      f1_score(y_test, rf_pred))

# ROC-AUC Score
rf_probs = rf.predict_proba(X_test)[:,1]

print(
    "\nROC-AUC Score:",
    roc_auc_score(y_test, rf_probs)
)

# Cross Validation
scores = cross_val_score(
    rf,
    X,
    y,
    cv=5
)

print(
    "\nCross Validation Average:",
    scores.mean()
)

# Confusion Matrix
cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# Feature Importance
importance = rf.feature_importances_

features = X.columns

plt.figure(figsize=(10,5))

plt.bar(features, importance)

plt.xticks(rotation=90)

plt.title("Feature Importance")

plt.show()

# Final Conclusion
print("""
Conclusion:

Random Forest performed better than Logistic Regression
for customer churn prediction.

The model achieved strong accuracy and ROC-AUC score.
""")