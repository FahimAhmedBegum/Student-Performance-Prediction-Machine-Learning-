from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# File paths

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "student_performance_dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "baseline_actual_vs_predicted.csv"
GRAPH_PATH = OUTPUT_DIR / "baseline_actual_vs_predicted.png"


# Load and prepare dataset


df = pd.read_csv(DATA_PATH)

# Remove whitespace from column names
df.columns = df.columns.str.strip()

# Input features
features = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores"
]

# Prediction target
target = "Final_Exam_Score"

# Check that required columns exist
required_columns = ["Student_ID"] + features + [target]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Preserve student IDs for the prediction output
student_ids = df["Student_ID"]

# Select numerical features and target
model_data = df[features + [target]].copy()

# Convert required columns to numeric values
for column in features + [target]:
    model_data[column] = pd.to_numeric(
        model_data[column],
        errors="coerce"
    )

# Remove rows with missing or invalid values
valid_rows = model_data.notna().all(axis=1)

model_data = model_data.loc[valid_rows]
student_ids = student_ids.loc[valid_rows]

X = model_data[features].to_numpy(dtype=float)
y = model_data[target].to_numpy(dtype=float)

print("Dataset Preparation")
print("-------------------")
print(f"Total dataset records: {len(df)}")
print(f"Usable dataset records: {len(X)}")


# Split dataset into training and testing sets

np.random.seed(42)

indices = np.random.permutation(len(X))

# 80% training, 20% testing
split_index = int(len(X) * 0.8)

train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

test_student_ids = student_ids.iloc[test_indices].to_numpy()

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")



# 4. Multiple Linear Regression using OLS

# Add a column of ones for the intercept
X_train_with_intercept = np.column_stack((
    np.ones(len(X_train)),
    X_train
))

X_test_with_intercept = np.column_stack((
    np.ones(len(X_test)),
    X_test
))

# Calculate coefficients using Ordinary Least Squares
coefficients = np.linalg.lstsq(
    X_train_with_intercept,
    y_train,
    rcond=None
)[0]

# Separate intercept and feature coefficients
intercept = coefficients[0]
feature_coefficients = coefficients[1:]


# 5. Generate predictions

predictions = X_test_with_intercept @ coefficients


# 6. Evaluate model performance


mae = np.mean(np.abs(y_test - predictions))

rmse = np.sqrt(
    np.mean((y_test - predictions) ** 2)
)

ss_res = np.sum((y_test - predictions) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

if ss_tot == 0:
    r2 = float("nan")
else:
    r2 = 1 - (ss_res / ss_tot)


print("\nBaseline Multiple Linear Regression Results")
print("-------------------------------------------")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")



# 7. Display regression equation

print("\nRegression Equation")
print("-------------------")

equation = f"Predicted Score = {intercept:.4f}"

for feature, coefficient in zip(features, feature_coefficients):
    sign = "+" if coefficient >= 0 else "-"
    equation += f" {sign} {abs(coefficient):.4f}({feature})"

print(equation)


# 8. Save actual and predicted scores to CSV

predictions_df = pd.DataFrame({
    "Student_ID": test_student_ids,
    "Actual_Final_Exam_Score": y_test,
    "Predicted_Final_Exam_Score": predictions
})

predictions_df.to_csv(CSV_PATH, index=False)

print(f"\nPredictions saved to: {CSV_PATH}")


# Plot actual vs predicted scores

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7,
    edgecolors="black"
)

# Reference line for perfect predictions
min_score = min(y_test.min(), predictions.min())
max_score = max(y_test.max(), predictions.max())

plt.plot(
    [min_score, max_score],
    [min_score, max_score],
    linestyle="--",
    label="Perfect predictions"
)

plt.xlabel("Actual Final Exam Score")
plt.ylabel("Predicted Final Exam Score")

plt.title(
    "Baseline Multiple Linear Regression: Actual vs Predicted"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(GRAPH_PATH, dpi=300)
plt.close()

print(f"Graph saved to: {GRAPH_PATH}")
