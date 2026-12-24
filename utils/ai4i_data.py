from math import tau
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_SEED = 42
FAILURE_MODES = ("TWF", "HDF", "PWF", "OSF", "RNF")


def load_data():
    dataset_path = Path(__file__).resolve().parents[1] / "ai4i2020.csv"
    return pd.read_csv(dataset_path)


def split_data():
    data = load_data()
    target = "Machine failure"
    numeric_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    input_features = ["Type", *numeric_features]
    X = data[input_features]
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED,
    )
    return X_train, X_test, y_train, y_test, numeric_features


def validation_folds(features, labels):
    """Return the common train/validation folds for model development."""
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    return list(split.split(features, labels))


def classifier_pipeline(numeric_columns, classifier):
    """Fit numeric scaling and product-type encoding alongside the classifier."""
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_columns),
        ("product_type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    return make_pipeline(preprocessing, classifier)


def add_engineered_features(features):
    angular_speed = features["Rotational speed [rpm]"] * tau / 60
    return features.assign(**{
        "Temperature difference [K]": (
            features["Process temperature [K]"] - features["Air temperature [K]"]
        ),
        "Estimated power [W]": features["Torque [Nm]"] * angular_speed,
        "Torque x tool wear [Nm min]": features["Torque [Nm]"] * features["Tool wear [min]"],
    })
