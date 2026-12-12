# Diabetes Risk Prediction

**Project owner:** Yasin Ghulam Muhiuddin  
**Project type:** Binary classification / supervised machine learning

## 1. Problem definition

Predict the dataset label `at_risk_diabetes` (0 = not labelled at risk, 1 = labelled at risk) from age, BMI, glucose level, physical activity, family history and smoking status. The intended audience is an educational/research audience evaluating a tabular classification workflow. This is a demonstration model, not a medical diagnostic or screening device.

**Success criteria:** evaluate a held-out test set using ROC-AUC, precision, recall, F1, accuracy and a confusion matrix. Because missing a potentially at-risk case can be important, interpret recall alongside precision; no universal clinical threshold is assumed.

## 2. Dataset

Source file: `data/raw/diabetes_risk_dataset.csv` (copied from the Desktop source file). The target is `at_risk_diabetes`. The project checks schema, types, missing values, duplicates, class balance, distributions, outliers and feature/target relationships before training.

## 3–9. Reproducible workflow

Run from this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

`train.py` performs data validation and EDA, stratified train/validation/test splitting, preprocessing inside leakage-safe scikit-learn pipelines, baseline Logistic Regression and tuned Random Forest comparison, validation-based model selection, and one final evaluation on the untouched test set. It writes figures and CSV/JSON reports under `reports/` and the selected model to `models/diabetes_risk_model.joblib`.

For a single-record prediction after training:

```bash
python src/predict.py --age 34 --bmi 27.5 --glucose-level 110 --physical-activity-level moderate --family-history 1 --smoker 0
```

The prediction script returns a model probability and class using the selected model's default 0.50 threshold. This threshold is illustrative and should be calibrated for any real use.

## Data dictionary

| Column | Meaning | Expected form |
|---|---|---|
| `age` | Age | Numeric |
| `bmi` | Body mass index | Numeric |
| `glucose_level` | Glucose measurement | Numeric |
| `physical_activity_level` | Activity category | Categorical (`low`, `moderate`, etc.) |
| `family_history` | Family-history indicator | Binary |
| `smoker` | Smoking indicator | Binary |
| `at_risk_diabetes` | Prediction target | Binary (0/1) |

## Important methodological notes

- The test partition is not used for fitting, preprocessing, tuning or model selection.
- Imputation, one-hot encoding and scaling are fitted only on training folds via pipelines.
- Outliers are inspected and visualized; rows are not automatically deleted because extreme values may be valid observations.
- Duplicate rows and missingness are reported; exact duplicate rows are removed before splitting.
- The Random Forest search uses cross-validation on the training partition; validation performance selects between candidates.
- The final test score is an estimate for this dataset split, not proof of generalization to a different population.
- Confirm the dataset provenance, measurement units, collection process, consent and representativeness before drawing substantive conclusions.

## Project structure

```text
Diabetes_Risk_Prediction_Yasin_Ghulam_Muhiuddin/
├── data/raw/diabetes_risk_dataset.csv
├── models/                       # trained model and metadata
├── reports/figures/              # EDA and evaluation plots
├── reports/                      # metrics, data audit and final report
├── src/train.py                  # complete reproducible ML workflow
├── src/predict.py                # command-line inference
├── requirements.txt
└── README.md
```

## Reproducibility

The training script fixes random seeds and records package versions, split sizes, selected parameters and metrics. Re-run `python src/train.py` to regenerate artifacts. If the source dataset changes, rerun the full workflow and review the new reports.
