from pathlib import Path
from itertools import combinations_with_replacement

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

CSV_PATH = OUTPUT_DIR / "experiment2_actual_vs_predicted.csv"
GRAPH_PATH = OUTPUT_DIR / "experiment2_actual_vs_predicted.png"

# Load and prepare dataset

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

features = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores"
]

target = "Final_Exam_Score"

required_columns = ["Student_ID"] + features + [target]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

student_ids = df["Student_ID"]

model_data = df[features + [target]].copy()

for column in features + [target]:
    model_data[column] = pd.to_numeric(
        model_data[column],
        errors="coerce"
    )

valid_rows = model_data.notna().all(axis=1)

model_data = model_data.loc[valid_rows]
student_ids = student_ids.loc[valid_rows]

X = model_data[features].to_numpy(dtype=float)
y = model_data[target].to_numpy(dtype=float)

print("Experiment 2: Polynomial Feature Engineering")
print("--------------------------------------------")
print(f"Usable dataset records: {len(X)}")


# Train-test split

# Same split as baseline_model.py and experiment1.py
np.random.seed(42)

indices = np.random.permutation(len(X))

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

# Generate polynomial features


def generate_polynomial_features(X_data, degree):

    polynomial_columns = []

    feature_names = []

    number_of_features = X_data.shape[1]

    # Generate combinations of original features
    for current_degree in range(1, degree + 1):

        combinations = combinations_with_replacement(
            range(number_of_features),
            current_degree
        )

        for combination in combinations:

            values = np.ones(len(X_data))

            name_parts = []

            for feature_index in combination:

                values *= X_data[:, feature_index]

                name_parts.append(features[feature_index])

            polynomial_columns.append(values)

            feature_names.append(
                " * ".join(name_parts)
            )

    polynomial_matrix = np.column_stack(polynomial_columns)

    return polynomial_matrix, feature_names


# Standardise polynomial features

def standardise_features(X_data, mean=None, std=None):

    if mean is None:
        mean = np.mean(X_data, axis=0)

    if std is None:
        std = np.std(X_data, axis=0)

    # Avoid division by zero
    std = np.where(std == 0, 1, std)

    X_scaled = (X_data - mean) / std

    return X_scaled, mean, std

# Ridge Regression algorithm

def train_ridge(X_data, y_data, alpha):

    # Add intercept column
    X_with_intercept = np.column_stack((
        np.ones(len(X_data)),
        X_data
    ))

    # Ridge penalty matrix.
    # The intercept is not penalised.
    penalty_matrix = np.eye(X_with_intercept.shape[1])

    penalty_matrix[0, 0] = 0

    # Solve the regularised least-squares problem
    augmented_X = np.vstack((
        X_with_intercept,
        np.sqrt(alpha) * penalty_matrix
    ))

    augmented_y = np.concatenate((
        y_data,
        np.zeros(X_with_intercept.shape[1])
    ))

    coefficients = np.linalg.lstsq(
        augmented_X,
        augmented_y,
        rcond=None
    )[0]

    return coefficients


def predict_ridge(X_data, coefficients):

    X_with_intercept = np.column_stack((
        np.ones(len(X_data)),
        X_data
    ))

    return X_with_intercept @ coefficients

# Define experiment configurations

polynomial_degrees = [1, 2]

regularisation_strengths = [
    0.01,
    0.1,
    1,
    10,
    100
]

number_of_folds = min(5, len(X_train))

if number_of_folds < 2:
    raise ValueError(
        "Not enough training samples for cross-validation."
    )

# Create reproducible cross-validation folds
rng = np.random.default_rng(42)

shuffled_indices = rng.permutation(len(X_train))

folds = np.array_split(
    shuffled_indices,
    number_of_folds
)

# Cross-validation and model selection

results = []

print("\nTesting polynomial degrees and regularisation")
print("---------------------------------------------")

for degree in polynomial_degrees:

    X_polynomial, feature_names = generate_polynomial_features(
        X_train,
        degree
    )

    for alpha in regularisation_strengths:

        fold_rmse_scores = []

        for fold_number in range(number_of_folds):

            validation_indices = folds[fold_number]

            training_indices = np.concatenate([
                folds[i]
                for i in range(number_of_folds)
                if i != fold_number
            ])

            X_fold_train = X_polynomial[training_indices]
            X_fold_validation = X_polynomial[validation_indices]

            y_fold_train = y_train[training_indices]
            y_fold_validation = y_train[validation_indices]

            # Fit scaling using only the current training fold
            X_fold_train_scaled, fold_mean, fold_std = (
                standardise_features(X_fold_train)
            )

            X_fold_validation_scaled, _, _ = (
                standardise_features(
                    X_fold_validation,
                    fold_mean,
                    fold_std
                )
            )

            # Train Ridge Regression
            coefficients = train_ridge(
                X_fold_train_scaled,
                y_fold_train,
                alpha
            )

            # Predict validation scores
            predictions = predict_ridge(
                X_fold_validation_scaled,
                coefficients
            )

            # Calculate validation RMSE
            fold_rmse = np.sqrt(
                np.mean(
                    (y_fold_validation - predictions) ** 2
                )
            )

            fold_rmse_scores.append(fold_rmse)

        average_rmse = np.mean(fold_rmse_scores)

        results.append({
            "Polynomial_Degree": degree,
            "Regularisation_Strength": alpha,
            "Cross_Validation_RMSE": average_rmse
        })

        print(
            f"Degree: {degree}, Alpha: {alpha}: "
            f"Average CV RMSE = {average_rmse:.3f}"
        )


# Select the best configuration

best_result = min(
    results,
    key=lambda result: result["Cross_Validation_RMSE"]
)

best_degree = best_result["Polynomial_Degree"]
best_alpha = best_result["Regularisation_Strength"]

print("\nBest Configuration")
print("------------------")
print(f"Polynomial degree: {best_degree}")
print(f"Regularisation strength: {best_alpha}")
print(
    f"Cross-validation RMSE: "
    f"{best_result['Cross_Validation_RMSE']:.3f}"
)


# Train final model using selected configuration

X_train_polynomial, final_feature_names = (
    generate_polynomial_features(
        X_train,
        best_degree
    )
)

X_test_polynomial, _ = generate_polynomial_features(
    X_test,
    best_degree
)

# Fit scaling using the complete training set
X_train_scaled, final_mean, final_std = (
    standardise_features(X_train_polynomial)
)

X_test_scaled, _, _ = standardise_features(
    X_test_polynomial,
    final_mean,
    final_std
)

# Train final Ridge Regression model
final_coefficients = train_ridge(
    X_train_scaled,
    y_train,
    best_alpha
)

# Generate test predictions
predictions = predict_ridge(
    X_test_scaled,
    final_coefficients
)

# Evaluate final model

mae = np.mean(
    np.abs(y_test - predictions)
)

rmse = np.sqrt(
    np.mean((y_test - predictions) ** 2)
)

ss_res = np.sum(
    (y_test - predictions) ** 2
)

ss_tot = np.sum(
    (y_test - np.mean(y_test)) ** 2
)

r2 = (
    1 - (ss_res / ss_tot)
    if ss_tot != 0
    else float("nan")
)

print("\nExperiment 2 Results")
print("--------------------")
print(f"Selected polynomial degree: {best_degree}")
print(f"Selected regularisation strength: {best_alpha}")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")

# Save actual and predicted scores to CSV

predictions_df = pd.DataFrame({
    "Student_ID": test_student_ids,
    "Actual_Final_Exam_Score": y_test,
    "Predicted_Final_Exam_Score": predictions
})

predictions_df.to_csv(
    CSV_PATH,
    index=False
)

print(f"\nPredictions saved to: {CSV_PATH}")

# Plot actual vs predicted scores


plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7,
    edgecolors="black"
)

min_score = min(
    y_test.min(),
    predictions.min()
)

max_score = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [min_score, max_score],
    [min_score, max_score],
    linestyle="--",
    label="Perfect predictions"
)

plt.xlabel("Actual Final Exam Score")
plt.ylabel("Predicted Final Exam Score")

plt.title(
    "Experiment 2: Polynomial Ridge Regression - Actual vs Predicted"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPH_PATH,
    dpi=300
)

plt.close()

print(f"Graph saved to: {GRAPH_PATH}")
