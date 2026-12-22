from math import tau
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    dataset_path = Path(__file__).with_name("ai4i2020.csv")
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
        X, y, test_size=0.20, stratify=y, random_state=42,
    )
    return X_train, X_test, y_train, y_test, numeric_features



def add_engineered_features(features):
    angular_speed = features["Rotational speed [rpm]"] * tau / 60
    return features.assign(**{
        "Temperature difference [K]": (
            features["Process temperature [K]"] - features["Air temperature [K]"]
        ),
        "Estimated power [W]": features["Torque [Nm]"] * angular_speed,
        "Torque x tool wear [Nm min]": features["Torque [Nm]"] * features["Tool wear [min]"],
    })
