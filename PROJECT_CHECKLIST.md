# Teacher's ML Project Checklist

- [x] 1. Define the prediction target, users, ML task and evaluation criteria.
- [x] 2. Load the supplied CSV and inspect rows, columns, data types and target counts.
- [x] 3. EDA: missing values, duplicates, outlier audit, distributions, numeric correlations and target balance.
- [x] 4. Preprocessing: numeric median imputation and scaling; categorical mode imputation and one-hot encoding; exact duplicate removal; outliers audited rather than blindly removed.
- [x] 5. Stratified train/validation/test split (70/15/15).
- [x] 6. Train Logistic Regression baseline and tune Random Forest using cross-validation on training data.
- [x] 7. Compare validation ROC-AUC, accuracy, precision, recall and F1.
- [x] 8. Select the model using validation ROC-AUC; keep the test set out of tuning and selection.
- [x] 9. Evaluate the selected model once on the untouched test set and save metrics/plots.
- [x] Optional deployment preparation: command-line prediction script and serialized model.

Run `python src/train.py` to reproduce training. Run `python src/predict.py --help` for inference arguments.

Important: this is a classroom ML exercise, not a medical diagnosis tool. Validate the dataset's source and clinical relevance before any real-world interpretation.
