# Diabetes Risk Prediction — Results

**Project owner:** Yasin Ghulam Muhiuddin

## Dataset and preparation
- Original rows: 100,000
- Original columns: 7
- Exact duplicate rows removed: 6
- Usable rows: 99,994
- Target counts: {0: 79263, 1: 20731}

## Data split
- Training: 69,995 (70.0%)
- Validation: 14,999 (15.0%)
- Final test: 15,000 (15.0%)

## Validation model comparison
- Logistic Regression ROC-AUC: 0.8846
- Tuned Random Forest ROC-AUC: 0.9589
- Selected model: **Tuned Random Forest**

## Final untouched test metrics
- ROC-AUC: 0.9606
- Accuracy: 0.9101
- Precision: 0.7448
- Recall: 0.8614
- F1: 0.7989
- Confusion matrix (actual rows 0/1, predicted columns 0/1): [[10972, 918], [431, 2679]]

## Limitations
These scores describe only this held-out split. They do not establish clinical validity, causality, calibration, fairness, or generalization to another population. The 0.50 threshold is illustrative, not a clinically approved threshold. Verify data provenance, units, collection methodology, representativeness and clinical validity before any real-world use.

See the audit CSV/JSON files and figures in this reports directory for supporting EDA and evaluation outputs.
