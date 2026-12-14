
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations_with_replacement

# File paths

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "student_performance_dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "experiment3_actual_vs_predicted.csv"
GRAPH_PATH = OUTPUT_DIR / "experiment3_actual_vs_predicted.png"


# Load dataset


df = pd.read_csv(DATA_PATH)

FEATURES = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores"
]

TARGET = "Final_Exam_Score"

df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

X = df[FEATURES].to_numpy(dtype=float)
y = df[TARGET].to_numpy(dtype=float)

student_ids = (
    df["Student_ID"].to_numpy()
    if "Student_ID" in df.columns
    else np.arange(len(df))
)


# Train-test split (80/20, random seed 42)


np.random.seed(42)

indices = np.random.permutation(len(X))
split_index = int(0.8 * len(X))

train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

test_student_ids = student_ids[test_indices]


# Feature standardisation

def standardise_features(X_train, X_other):

    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    std[std == 0] = 1

    return (
        (X_train - mean) / std,
        (X_other - mean) / std
    )


# Polynomial feature generation

def create_polynomial_features(X):

    n_samples, n_features = X.shape

    polynomial_columns = []

    # Include squared and interaction terms
    for degree in range(1, 3):

        for combination in combinations_with_replacement(
            range(n_features), degree
        ):

            column = np.prod(X[:, combination], axis=1)
            polynomial_columns.append(column)

    return np.column_stack(polynomial_columns)


# Ordinary Least Squares model


def fit_ols(X, y):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    coefficients = np.linalg.lstsq(
        X_design,
        y,
        rcond=None
    )[0]

    return coefficients


def predict_ols(X, coefficients):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    return X_design @ coefficients

# Polynomial Ridge Regression model

def fit_ridge(X, y, alpha):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    identity = np.eye(X_design.shape[1])

    # Do not penalise the intercept
    identity[0, 0] = 0

    coefficients = np.linalg.solve(
        X_design.T @ X_design + alpha * identity,
        X_design.T @ y
    )

    return coefficients


def predict_ridge(X, coefficients):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    return X_design @ coefficients

# Train both models and combine predictions


def train_hybrid(X_train, y_train, X_other, alpha, ridge_weight):

    # Standardise original numerical features
    X_train_scaled, X_other_scaled = standardise_features(
        X_train,
        X_other
    )

    # Model 1: Ordinary Least Squares
    ols_coefficients = fit_ols(
        X_train_scaled,
        y_train
    )

    ols_predictions = predict_ols(
        X_other_scaled,
        ols_coefficients
    )

    # Model 2: Polynomial Ridge Regression
    X_train_poly = create_polynomial_features(X_train_scaled)
    X_other_poly = create_polynomial_features(X_other_scaled)

    # Standardise polynomial features using training data only
    X_train_poly_scaled, X_other_poly_scaled = standardise_features(
        X_train_poly,
        X_other_poly
    )

    ridge_coefficients = fit_ridge(
        X_train_poly_scaled,
        y_train,
        alpha
    )

    ridge_predictions = predict_ridge(
        X_other_poly_scaled,
        ridge_coefficients
    )

    # Weighted hybrid prediction
    hybrid_predictions = (
        (1 - ridge_weight) * ols_predictions
        + ridge_weight * ridge_predictions
    )

    return hybrid_predictions


# Five-fold cross-validation


alphas = [0.01, 0.1, 1, 10, 100]

ridge_weights = [0.25, 0.50, 0.75]

number_of_folds = min(5, len(X_train))

if number_of_folds < 2:
    raise ValueError("Not enough training samples for cross-validation.")

fold_indices = np.array_split(
    np.random.default_rng(42).permutation(len(X_train)),
    number_of_folds
)

best_mse = float("inf")
best_alpha = None
best_weight = None

print("Hybrid model cross-validation")
print("-----------------------------")

for alpha in alphas:

    for ridge_weight in ridge_weights:

        fold_errors = []

        for fold in range(number_of_folds):

            validation_indices = fold_indices[fold]

            training_indices = np.concatenate([
                fold_indices[i]
                for i in range(number_of_folds)
                if i != fold
            ])

            X_fold_train = X_train[training_indices]
            X_fold_validation = X_train[validation_indices]

            y_fold_train = y_train[training_indices]
            y_fold_validation = y_train[validation_indices]

            predictions = train_hybrid(
                X_fold_train,
                y_fold_train,
                X_fold_validation,
                alpha,
                ridge_weight
            )

            mse = np.mean(
                (y_fold_validation - predictions) ** 2
            )

            fold_errors.append(mse)

        average_mse = np.mean(fold_errors)

        print(
            f"Alpha: {alpha:<6} "
            f"Ridge weight: {ridge_weight:.2f} "
            f"CV MSE: {average_mse:.4f}"
        )

        if average_mse < best_mse:

            best_mse = average_mse
            best_alpha = alpha
            best_weight = ridge_weight


print("\nSelected parameters")
print("--------------------")
print("Best alpha:", best_alpha)
print("Best Ridge weight:", best_weight)
print("Best CV MSE:", round(best_mse, 4))


# Train final hybrid model


predictions = train_hybrid(
    X_train,
    y_train,
    X_test,
    best_alpha,
    best_weight
)


# Evaluate model


mae = np.mean(np.abs(y_test - predictions))

rmse = np.sqrt(
    np.mean((y_test - predictions) ** 2)
)

ss_res = np.sum((y_test - predictions) ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)

r2 = (
    1 - (ss_res / ss_total)
    if ss_total != 0
    else float("nan")
)

print("\nExperiment 3 - Hybrid Linear Regression")
print("---------------------------------------")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")
print(f"Ridge alpha: {best_alpha}")
print(f"Ridge prediction weight: {best_weight:.2f}")
print(f"OLS prediction weight: {1 - best_weight:.2f}")


# Export predictions


results = pd.DataFrame({
    "Student_ID": test_student_ids,
    "Actual_Score": y_test,
    "Predicted_Score": predictions
})

results.to_csv(CSV_PATH, index=False)

print("\nPredictions saved to:", CSV_PATH)


# Actual vs predicted graph


plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7,
    label="Hybrid predictions"
)

minimum = min(np.min(y_test), np.min(predictions))
maximum = max(np.max(y_test), np.max(predictions))

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Experiment 3: Hybrid Linear Regression")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR, dpi=300)
plt.show()

print("Graph saved to:", OUTPUT_DIR)
