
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

CSV_PATH = OUTPUT_DIR / "noise_testing_summary.csv"
GRAPH_PATH = OUTPUT_DIR / "noise_testing_comparison.png"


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


# Train-test split

np.random.seed(42)

indices = np.random.permutation(len(X))
split_index = int(0.8 * len(X))

train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]


# Standardise features

def standardise_features(X_train, X_other):

    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    std[std == 0] = 1

    return (
        (X_train - mean) / std,
        (X_other - mean) / std
    )


X_train_scaled, X_test_scaled = standardise_features(
    X_train,
    X_test
)


# Polynomial feature generation

def create_polynomial_features(X):

    n_samples, n_features = X.shape
    columns = []

    for degree in range(1, 3):

        for combination in combinations_with_replacement(
            range(n_features), degree
        ):

            columns.append(
                np.prod(X[:, combination], axis=1)
            )

    return np.column_stack(columns)


# Ordinary Least Squares

def fit_ols(X, y):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    return np.linalg.lstsq(
        X_design,
        y,
        rcond=None
    )[0]


def predict_ols(X, coefficients):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    return X_design @ coefficients


# Polynomial Ridge Regression

def fit_ridge(X, y, alpha):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    identity = np.eye(X_design.shape[1])
    identity[0, 0] = 0

    return np.linalg.solve(
        X_design.T @ X_design + alpha * identity,
        X_design.T @ y
    )


def predict_ridge(X, coefficients):

    X_design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    return X_design @ coefficients


# Train both models

# Baseline OLS
ols_coefficients = fit_ols(
    X_train_scaled,
    y_train
)

# Polynomial Ridge
X_train_poly = create_polynomial_features(X_train_scaled)

poly_mean = np.mean(X_train_poly, axis=0)
poly_std = np.std(X_train_poly, axis=0)
poly_std[poly_std == 0] = 1

X_train_poly_scaled = (
    X_train_poly - poly_mean
) / poly_std

ridge_alpha = 1

ridge_coefficients = fit_ridge(
    X_train_poly_scaled,
    y_train,
    ridge_alpha
)


# Evaluation metrics

def calculate_metrics(actual, predicted):

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    ss_res = np.sum((actual - predicted) ** 2)
    ss_total = np.sum((actual - np.mean(actual)) ** 2)

    r2 = (
        1 - ss_res / ss_total
        if ss_total != 0
        else float("nan")
    )

    return mae, rmse, r2


# Noise testing

noise_levels = [0, 0.05, 0.10, 0.20, 0.30, 0.50]

number_of_repeats = 100

rng = np.random.default_rng(42)

models = ["Baseline OLS", "Hybrid Regression"]

results = []

print("Starting noise testing...")
print("-------------------------")

for noise_level in noise_levels:

    model_metrics = {
        model: []
        for model in models
    }

    for repeat in range(number_of_repeats):

        # Add Gaussian noise to standardised test features
        noise = rng.normal(
            loc=0,
            scale=noise_level,
            size=X_test_scaled.shape
        )

        X_noisy = X_test_scaled + noise

        # Baseline predictions
        ols_predictions = predict_ols(
            X_noisy,
            ols_coefficients
        )

        # Polynomial Ridge predictions
        X_noisy_poly = create_polynomial_features(X_noisy)

        X_noisy_poly_scaled = (
            X_noisy_poly - poly_mean
        ) / poly_std

        ridge_predictions = predict_ridge(
            X_noisy_poly_scaled,
            ridge_coefficients
        )

        # Hybrid prediction: 75% OLS, 25% Ridge
        hybrid_predictions = (
            0.75 * ols_predictions
            + 0.25 * ridge_predictions
        )

        # Calculate metrics
        ols_metrics = calculate_metrics(
            y_test,
            ols_predictions
        )

        hybrid_metrics = calculate_metrics(
            y_test,
            hybrid_predictions
        )

        model_metrics["Baseline OLS"].append(ols_metrics)
        model_metrics["Hybrid Regression"].append(hybrid_metrics)

    # Average results over 100 repetitions
    for model in models:

        metrics_array = np.array(model_metrics[model])

        results.append({
            "Model": model,
            "Noise_Level": noise_level,
            "MAE": np.mean(metrics_array[:, 0]),
            "MAE_Std": np.std(metrics_array[:, 0]),
            "RMSE": np.mean(metrics_array[:, 1]),
            "RMSE_Std": np.std(metrics_array[:, 1]),
            "R2": np.mean(metrics_array[:, 2]),
            "R2_Std": np.std(metrics_array[:, 2])
        })


# Export results

results_df = pd.DataFrame(results)

results_df.to_csv(CSV_PATH, index=False)

print("\nNoise Testing Results")
print("---------------------")

print(
    results_df[
        ["Model", "Noise_Level", "MAE", "RMSE", "R2"]
    ].to_string(index=False)
)

print("\nResults saved to:", CSV_PATH)


# Plot MAE comparison

plt.figure(figsize=(9, 6))

for model in models:

    model_data = results_df[
        results_df["Model"] == model
    ]

    plt.plot(
        model_data["Noise_Level"] * 100,
        model_data["MAE"],
        marker="o",
        label=model
    )

plt.xlabel("Input Noise Level (%)")
plt.ylabel("Average MAE")
plt.title("Model Robustness Under Increasing Input Noise")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(GRAPH_PATH, dpi=300)
plt.show()

print("Graph saved to:", GRAPH_PATH)
