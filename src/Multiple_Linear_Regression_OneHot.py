
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Load the dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "student_performance_dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "experiment1_actual_vs_predicted.csv"
GRAPH_PATH = OUTPUT_DIR / "experiment1_actual_vs_predicted.png"

data = pd.read_csv(DATA_PATH)

# Remove accidental spaces from column names
data.columns = data.columns.str.strip()

# Select numerical and categorical features


numerical_features = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores"
]

categorical_features = [
    "Gender",
    "Parental_Education_Level",
    "Internet_Access_at_Home",
    "Extracurricular_Activities"
]

target = "Final_Exam_Score"

# Keep Student_ID for the prediction output only
required_columns = (
    numerical_features
    + categorical_features
    + [target]
)

# Check that the expected columns exist
missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Prepare the data


# Convert numerical columns to numeric values
for column in numerical_features + [target]:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

# Remove rows with missing numerical predictors or target
data = data.dropna(
    subset=numerical_features + [target]
).reset_index(drop=True)

# Replace missing categorical values with "Unknown"
# and convert categories to strings
for column in categorical_features:
    data[column] = (
        data[column]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

# Store student IDs separately
if "Student_ID" in data.columns:
    student_ids = data["Student_ID"].copy()
else:
    student_ids = pd.Series(
        data.index,
        name="Student_ID"
    )

X = data[numerical_features + categorical_features]
y = data[target].to_numpy()


# Create the same 80/20 split as the baseline

np.random.seed(42)

indices = np.random.permutation(len(X))

split_index = int(len(X) * 0.8)

train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train_raw = X.iloc[train_indices].copy()
X_test_raw = X.iloc[test_indices].copy()

y_train = y[train_indices]
y_test = y[test_indices]

test_student_ids = student_ids.iloc[test_indices].to_numpy()

# Apply one-hot encoding
# Convert categorical variables into numerical columns.
# drop_first=True avoids unnecessary duplicate columns
# for categories represented by the remaining columns.

X_train = pd.get_dummies(
    X_train_raw,
    columns=categorical_features,
    drop_first=True,
    dtype=float
)

X_test = pd.get_dummies(
    X_test_raw,
    columns=categorical_features,
    drop_first=True,
    dtype=float
)

# Make sure the test data has exactly the same columns as the training data.
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

X_train = X_train.to_numpy(dtype=float)
X_test = X_test.to_numpy(dtype=float)

# Train Multiple Linear Regression manually


# Add the intercept column
X_train_with_intercept = np.column_stack(
    (np.ones(len(X_train)), X_train)
)

X_test_with_intercept = np.column_stack(
    (np.ones(len(X_test)), X_test)
)

# Calculate coefficients using the least-squares method
coefficients = np.linalg.lstsq(
    X_train_with_intercept,
    y_train,
    rcond=None
)[0]


# Generate predictions

predictions = X_test_with_intercept @ coefficients

# Evaluate the model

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

print("\nExperiment 1: Multiple Linear Regression")
print("with Categorical Feature Encoding")
print("----------------------------------------")

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Number of predictors after encoding: {X_train.shape[1]}")

print(f"\nMAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")


# Save actual vs predicted results


results = pd.DataFrame({
    "Student_ID": test_student_ids,
    "Actual_Final_Exam_Score": y_test,
    "Predicted_Final_Exam_Score": predictions
})

results.to_csv(CSV_PATH, index=False)

print(f"\nResults saved to: {CSV_PATH}")


# Plot actual vs predicted results

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7
)

# Perfect prediction reference line
minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Final Exam Score")
plt.ylabel("Predicted Final Exam Score")
plt.title("Experiment 1: Actual vs Predicted Scores")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(GRAPH_PATH, dpi=300)
plt.show()

print(f"Graph saved to: {GRAPH_PATH}")
