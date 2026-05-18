from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
]
CATEGORICAL_FEATURES = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus",
]
TARGET = "price"
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def get_data_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "housing.csv"


def load_data(path: Path | None = None) -> pd.DataFrame:
    data_path = path or get_data_path()
    return pd.read_csv(data_path)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
):
    x = df[FEATURE_COLUMNS]
    y = df[TARGET]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)
