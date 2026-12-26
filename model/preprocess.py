from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["experience"]
CATEGORICAL = ["education", "job_title", "location"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "salary"


def clean_data(df):
    return df.drop_duplicates().dropna(subset=[TARGET])


def build_pipeline(model):
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("prep", preprocessor), ("model", model)])
