import json
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "ai4i2020.csv")

FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

BEST_CONFIG = {
    "n_estimators": 50,
    "max_depth": 10,
    "random_state": 42,
}


def load_data():
    """Load the CSV, rename the five features, return X (features) and y (target)."""
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    })
    X = df[FEATURES]
    y = df["Machine failure"]
    return X, y


def split_data(X, y):
    """80/20 stratified split, same as 1a."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def train_model(X_train, y_train):
    """Train a RandomForestClassifier with the best configuration from 1c."""
    model = RandomForestClassifier(**BEST_CONFIG)
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }

    joblib.dump(model, os.path.join(BASE_DIR, "model.joblib"))
    with open(os.path.join(BASE_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved model.joblib and metrics.json")
    print(metrics)
