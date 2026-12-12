from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "diabetes_risk_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the dataset's diabetes-risk label (educational use only).")
    parser.add_argument("--age", type=float, required=True)
    parser.add_argument("--bmi", type=float, required=True)
    parser.add_argument("--glucose-level", type=float, required=True)
    parser.add_argument("--physical-activity-level", required=True)
    parser.add_argument("--family-history", type=int, choices=[0, 1], required=True)
    parser.add_argument("--smoker", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run: python src/train.py")
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{
        "age": args.age, "bmi": args.bmi, "glucose_level": args.glucose_level,
        "physical_activity_level": args.physical_activity_level,
        "family_history": args.family_history, "smoker": args.smoker,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    predicted = int(probability >= 0.5)
    print({"predicted_class": predicted, "probability_of_dataset_label_1": round(probability, 4), "threshold": 0.5})
    print("Educational demonstration only; not a medical diagnosis or clinical decision.")

if __name__ == "__main__":
    main()
