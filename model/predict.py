from pathlib import Path

import joblib

from model.preprocess import FEATURES

bundle = joblib.load(Path(__file__).parent / "salary_model.pkl")
MAE = bundle["mae"]
OPTIONS = bundle["options"]


def inference(data):
    """data: DataFrame with the feature columns. Returns predicted salaries."""
    return bundle["model"].predict(data[FEATURES])
