
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "production_model.pkl"
DATA_PATH = BASE_DIR / "data" / "features" / "features_v2.csv"


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_predictions():
    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)

    feature_columns = list(model.feature_names_in_)
    X = data[feature_columns].head(5)

    predictions = model.predict(X)

    assert len(predictions) == 5
    assert all(pd.notna(predictions))
