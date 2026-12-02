# SDS 307 - Homework 2
# Logistic Regression and Regularization
# Dataset: Bank Customer Churn (OpenML ID 46911)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# Save all results in one folder.
os.makedirs("HW2_output", exist_ok=True)

# --------------------------------------------------
# Task 1. Load the dataset and describe it
# --------------------------------------------------

data = fetch_openml(data_id=46911, as_frame=True, parser="liac-arff")

X = data.data.copy()
y = data.target.astype(str).str.strip().map({"No": 0, "Yes": 1})

# Customer ID is an identifier, not a useful predictor.
X = X.drop(columns=["customer_id", "CustomerId"], errors="ignore")

df = X.copy()
df["churn"] = y
df = df.dropna(subset=["churn"])

duplicates = df.duplicated().sum()
df = df.drop_duplicates()

X = df.drop(columns="churn")
y = df["churn"].astype(int)

print("DATASET")
print("OpenML ID:", 46911)
print("Rows:", len(df))
print("Predictors:", X.shape[1])
print("Duplicates removed:", duplicates)
print("\nClass counts:")
print(y.value_counts().sort_index())
print("\nClass percentages:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))
print("\nMissing values:")
print(X.isna().sum())
print("\nDescriptive statistics:")
print(X.describe(include="all"))

# --------------------------------------------------
# Task 2. Clean the data and create dummy variables
# Task 3. Split the data and scale numeric variables
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_columns = X_train.select_dtypes(exclude=np.number).columns.tolist()

# Fill missing values using information from the training set only.
for column in numeric_columns:
    median_value = X_train[column].median()
    X_train[column] = X_train[column].fillna(median_value)
    X_test[column] = X_test[column].fillna(median_value)

for column in categorical_columns:
    mode_value = X_train[column].mode().iloc[0]
    X_train[column] = X_train[column].fillna(mode_value)
    X_test[column] = X_test[column].fillna(mode_value)

# Convert categorical columns into dummy variables.
X_train = pd.get_dummies(X_train, drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, drop_first=True, dtype=int)

# Keep the same columns in the training and test data.
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Standardize numeric predictors. The scaler is fitted on training data only.
# Convert these columns to float first because scaling creates decimal values.
X_train[numeric_columns] = X_train[numeric_columns].astype(float)
X_test[numeric_columns] = X_test[numeric_columns].astype(float)

scaler = StandardScaler()
X_train[numeric_columns] = scaler.fit_transform(X_train[numeric_columns])
X_test[numeric_columns] = scaler.transform(X_test[numeric_columns])

print("\nDATA SPLIT")
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Features after encoding:", X_train.shape[1])

# --------------------------------------------------
# Task 4. Logistic regression with two predictors
# --------------------------------------------------

simple_features = ["age", "balance"]

simple_model = LogisticRegression(max_iter=5000)
simple_model.fit(X_train[simple_features], y_train)

simple_results = pd.DataFrame({
    "Feature": simple_features,
    "Coefficient": simple_model.coef_[0],
    "Odds_ratio": np.exp(simple_model.coef_[0])
})

print("\nTWO-FEATURE MODEL")
print(simple_results.to_string(index=False))
simple_results.to_csv("HW2_output/simple_model_coefficients.csv", index=False)

# --------------------------------------------------
# Task 5. Full logistic regression model
# --------------------------------------------------

full_model = LogisticRegression(max_iter=5000)
full_model.fit(X_train, y_train)

probabilities = full_model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.50).astype(int)

first_five = pd.DataFrame({
    "Actual": y_test.iloc[:5].to_numpy(),
    "Predicted_probability": probabilities[:5],
    "Predicted_class": predictions[:5]
})

print("\nFIRST FIVE TEST PREDICTIONS")
print(first_five.to_string(index=False))
first_five.to_csv("HW2_output/first_five_predictions.csv", index=False)

matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
accuracy = accuracy_score(y_test, predictions)

print("\nCONFUSION MATRIX")
print(matrix)
print("\nTEST ACCURACY:", round(accuracy, 4))

print("\nFULL MODEL METRICS")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
print("F1-score:", round(f1_score(y_test, predictions, zero_division=0), 4))

full_coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": full_model.coef_[0],
    "Odds_ratio": np.exp(full_model.coef_[0])
})
full_coefficients.to_csv("HW2_output/full_model_coefficients.csv", index=False)

# --------------------------------------------------
# Task 6. Compare regularization values
# --------------------------------------------------

regularization_results = []

for c_value in [0.01, 1, 100]:
    model = LogisticRegression(C=c_value, max_iter=5000)
    model.fit(X_train, y_train)
    c_predictions = model.predict(X_test)

    regularization_results.append({
        "C": c_value,
        "Test_accuracy": accuracy_score(y_test, c_predictions),
        "Balanced_accuracy": balanced_accuracy_score(y_test, c_predictions),
        "Precision": precision_score(y_test, c_predictions, zero_division=0),
        "Recall": recall_score(y_test, c_predictions, zero_division=0),
        "F1": f1_score(y_test, c_predictions, zero_division=0),
        "Coefficient_L2_norm": np.linalg.norm(model.coef_[0])
    })

regularization_table = pd.DataFrame(regularization_results)

print("\nREGULARIZATION COMPARISON")
print(regularization_table.to_string(index=False))
regularization_table.to_csv(
    "HW2_output/regularization_comparison.csv", index=False
)

# --------------------------------------------------
# Figures
# --------------------------------------------------

# Figure 1. Class balance.
class_counts = y.value_counts().sort_index()
plt.figure(figsize=(6, 4))
plt.bar(["Stayed (0)", "Churned (1)"], class_counts.values)
plt.title("Customer Churn: Class Distribution")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.savefig("HW2_output/figure1_class_balance.png", dpi=250)
plt.show()

# Figure 2. Confusion matrix.
plt.figure(figsize=(5, 4))
plt.imshow(matrix, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks([0, 1], ["Stayed", "Churned"])
plt.yticks([0, 1], ["Stayed", "Churned"])

for row in range(2):
    for column in range(2):
        plt.text(column, row, matrix[row, column],
                 ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.savefig("HW2_output/figure2_confusion_matrix.png", dpi=250)
plt.show()

# Figure 3. Regularization comparison.
regularization_table.set_index("C")[
    ["Test_accuracy", "Balanced_accuracy", "F1"]
].plot(kind="bar", figsize=(7, 4))

plt.title("Regularization: Test Metrics for Different C Values")
plt.xlabel("C")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("HW2_output/figure3_regularization_comparison.png", dpi=250)
plt.show()

print("\nAnalysis completed. Tables and figures are saved in HW2_output.")
