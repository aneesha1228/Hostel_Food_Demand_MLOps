
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load production model
MODEL_PATH = BASE_DIR / "models" / "production_model.pkl"
DATA_PATH = BASE_DIR / "data" / "features" / "features_v2.csv"

def predict_meal_demand():
    model = joblib.load(MODEL_PATH)

    data = pd.read_csv(DATA_PATH)

    # Get the exact feature columns used during training
    feature_columns = list(model.feature_names_in_)

    missing = set(feature_columns) - set(data.columns)
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = data[feature_columns].head(5)

    predictions = model.predict(X)

    print("Sample Meal Demand Predictions:")

    for i, prediction in enumerate(predictions, 1):
        print(f"Record {i}: {max(0, prediction):.0f} meals")

if __name__ == "__main__":
    predict_meal_demand()
