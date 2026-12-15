# Medical Insurance Cost Prediction

Predicting individual medical insurance charges (expenses) from age, gender, BMI, number of children, region and discount eligibility, on the Kaggle "Health Insurance Dataset" (medical_insurance.csv, 1,338 rows).

## The honest result

- Stacked ensemble (Gradient Boosting, CatBoost, LightGBM and Random Forest, with a linear meta-learner): cross-validated R2 0.88.
- Best single models on the same honest setup: CatBoost R2 0.88, Gradient Boosting R2 0.88.
- Evaluated with 5-fold cross-validation. On the held-out test set the stacking model scores MAE about 2,400 and RMSE about 4,300.

## The leakage finding: premium is the target in disguise

An earlier version of this notebook scored R2 0.9974. That number was not real: the `premium` column was left in as a predictor, and premium is computed from the target itself (1 to 2 percent of expenses in the data). A feature built from the target leaks the answer, so the model was mostly reading the target back.

With `premium` removed, the same stacked ensemble scores R2 0.88. The full quantified comparison is in the rebuilt Kaggle notebook: [Medical Insurance](https://www.kaggle.com/code/ahmadihossein/medical-insurance).

## Method

- Exploratory analysis, then feature engineering: age_squared, RobustScaler for numeric features, one-hot encoding (drop-first) for categoricals.
- Model comparison across Gradient Boosting, CatBoost, LightGBM, XGBoost, Random Forest, HistGradientBoosting and linear models, tuned with grid and randomized search and compared on MAE, RMSE and R2 under 5-fold cross-validation.
- Final model: a stacking ensemble of Gradient Boosting, CatBoost, LightGBM and Random Forest with a linear meta-learner.

## How to run

1. Use Python 3.10 or newer and install the dependencies: `pip install -r requirements.txt`
2. Open `medical-insurance.ipynb` and run it top to bottom. For the honest, leakage-free version, use the rebuilt Kaggle notebook linked above.

## Files

- `medical-insurance.ipynb` - the notebook. Note: the file in this repo is the earlier version, and its final results section still shows the leaked 0.9974 run. The honest rebuild lives on Kaggle (link above).
- `requirements.txt` - the Python libraries the notebook needs.

## What this project taught me

A near-perfect score is a warning sign, not a success: always check whether any input column is derived from the target before trusting the metric.
