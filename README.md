# Student Performance Prediction Using Machine Learning
Investigating Linear Regression Extensions for Student Academic Performance Prediction

## Overview

This project investigates the use of regression-based machine learning techniques to predict students' final examination scores using academic performance indicators.

The study reproduces a Multiple Linear Regression (MLR) baseline model and explores three experimental approaches to improve predictive performance through categorical feature encoding, polynomial feature engineering, Ridge regularisation and model hybridisation.

The project also evaluates model robustness by introducing different levels of Gaussian noise to the input features.

## Objectives

- Reproduce a baseline Multiple Linear Regression model using Ordinary Least Squares (OLS).
- Investigate whether demographic and environmental variables improve prediction accuracy.
- Explore non-linear relationships through polynomial feature engineering.
- Apply Ridge regularisation to control model complexity and reduce overfitting.
- Evaluate a hybrid regression model combining OLS and Polynomial Ridge Regression.
- Assess model robustness under increasing levels of Gaussian noise.

## Dataset

The dataset contains student-related information used to predict final examination scores.

The baseline model uses three numerical academic indicators:

- Study Hours per Week
- Attendance Rate
- Past Exam Scores

Additional categorical variables were incorporated in Experiment 1:

- Gender
- Parental Education Level
- Internet Access at Home
- Extracurricular Activities

The dataset was divided into 80% training data and 20% testing data using a fixed random seed to ensure reproducibility.

## Methodology

Four regression models were investigated.

### Baseline: Multiple Linear Regression

An Ordinary Least Squares (OLS) model was implemented using the three numerical academic indicators.

This model established the benchmark against which subsequent experiments were evaluated.

### Experiment 1: Categorical Feature Encoding

One-Hot Encoding was applied to four categorical variables to investigate whether demographic and environmental information could improve predictive performance.

The number of predictors increased from three to nine.

### Experiment 2: Polynomial Ridge Regression

Polynomial feature engineering was used to introduce squared and interaction terms, allowing the model to capture potential non-linear relationships.

Ridge regularisation was applied to reduce overfitting and improve model stability.

Five-fold cross-validation was used to select the polynomial degree and regularisation strength.

**Selected configuration:**
- Polynomial Degree: 2
- Ridge Alpha: 10

### Experiment 3: Hybrid Regression Model

A weighted ensemble approach combined predictions from the baseline OLS model and Polynomial Ridge Regression.

The final prediction was calculated using:

`ŷ = 0.75 × ŷOLS + 0.25 × ŷRidge`

Five-fold cross-validation was used to investigate regularisation strengths and prediction weights.

**Selected configuration:**
- OLS Weight: 0.75
- Ridge Weight: 0.25
- Ridge Alpha: 1

## Model Evaluation

Model performance was evaluated using three regression metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute prediction error.
- **Root Mean Squared Error (RMSE):** Measures prediction error while placing greater emphasis on larger errors.
- **R² (Coefficient of Determination):** Measures the proportion of variance in examination scores explained by the model.

### Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline MLR | 3.404 | 4.168 | 0.585 |
| Experiment 1: Categorical Encoding | 3.455 | 4.162 | 0.586 |
| Experiment 2: Polynomial Ridge | **3.365** | **4.153** | **0.588** |
| Experiment 3: Hybrid Regression | 3.386 | 4.157 | 0.587 |

Polynomial Ridge Regression achieved the strongest overall predictive performance, producing the lowest MAE and RMSE and the highest R².

The inclusion of categorical variables provided only marginal improvements, while the hybrid model performed slightly better than the baseline.

## Robustness Evaluation

A further evaluation investigated how sensitive the baseline OLS and hybrid models were to increasing levels of Gaussian noise.

Noise levels of 0%, 5%, 10%, 20%, 30% and 50% were introduced to the standardised test features.

For each noise level, 100 independent simulations were performed and the resulting evaluation metrics were averaged.

The results showed that prediction accuracy gradually decreased as noise increased. However, the hybrid model consistently achieved slightly lower prediction errors, indicating a modest robustness advantage under noisy conditions.

## Conclusion

The experiments demonstrate that controlled polynomial feature engineering combined with Ridge regularisation can improve student performance prediction beyond a conventional Multiple Linear Regression baseline.

Although the hybrid model did not outperform Polynomial Ridge Regression in overall predictive accuracy, it demonstrated slightly greater robustness under noisy input conditions.

Future work could investigate additional educational indicators, alternative machine learning algorithms and more advanced ensemble approaches.

## Technologies and Techniques

- Python
- Machine Learning
- Multiple Linear Regression
- Ordinary Least Squares (OLS)
- Polynomial Feature Engineering
- Ridge Regression
- One-Hot Encoding
- Cross-Validation
- Model Evaluation and Robustness Testing

## Author

**Fahim Ahmed Begum**

BSc Computer Science  
COMP1818 – Advanced Artificial Intelligence
