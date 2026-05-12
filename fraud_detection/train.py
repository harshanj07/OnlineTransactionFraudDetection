from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from preprocess import preprocess_for_training

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_CANDIDATES = [
    BASE_DIR / "data" / "online_fraud_detection_Large.csv",
    BASE_DIR / "data" / "transactions.csv",
]
RANDOM_STATE = 42


def resolve_data_path() -> Path:
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No dataset found in expected locations.")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_random_forest(x_train, y_train, x_test, y_test) -> dict:
    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    rf_model.fit(x_train, y_train)

    rf_predictions = rf_model.predict(x_test)
    rf_probabilities = rf_model.predict_proba(x_test)[:, 1]
    rf_metrics = evaluate_predictions(y_test, rf_predictions, rf_probabilities)

    joblib.dump(rf_model, MODELS_DIR / "random_forest.pkl")
    save_json(MODELS_DIR / "rf_metrics.json", rf_metrics)
    return {
        "metrics": rf_metrics,
        "predictions": rf_predictions.tolist(),
        "probabilities": rf_probabilities.tolist(),
        "model": rf_model,
    }


def train_xgboost(x_train, y_train, x_test, y_test) -> dict:
    xgb_model = XGBClassifier(
        n_estimators=350,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    xgb_model.fit(x_train, y_train)

    xgb_predictions = xgb_model.predict(x_test)
    xgb_probabilities = xgb_model.predict_proba(x_test)[:, 1]
    xgb_metrics = evaluate_predictions(y_test, xgb_predictions, xgb_probabilities)

    joblib.dump(xgb_model, MODELS_DIR / "xgboost_model.pkl")
    save_json(MODELS_DIR / "xgb_metrics.json", xgb_metrics)
    return {
        "metrics": xgb_metrics,
        "predictions": xgb_predictions.tolist(),
        "probabilities": xgb_probabilities.tolist(),
        "model": xgb_model,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data_path = resolve_data_path()
    if data_path.name != "online_fraud_detection_Large.csv":
        target_path = BASE_DIR / "data" / "online_fraud_detection_Large.csv"
        if not target_path.exists():
            target_path.write_bytes(data_path.read_bytes())
        data_path = target_path

    processed = preprocess_for_training(
        data_path=data_path,
        scaler_path=MODELS_DIR / "scaler.pkl",
    )
    x_train = processed["x_train"]
    y_train = processed["y_train"]
    x_test = processed["x_test"]
    y_test = processed["y_test"]
    feature_columns = processed["feature_columns"]

    rf_result = train_random_forest(x_train, y_train, x_test, y_test)
    xgb_result = train_xgboost(x_train, y_train, x_test, y_test)

    save_json(MODELS_DIR / "feature_columns.json", {"feature_columns": feature_columns})
    save_json(
        MODELS_DIR / "evaluation_dataset.json",
        {
            "y_test": y_test.tolist(),
            "rf_predictions": rf_result["predictions"],
            "rf_probabilities": rf_result["probabilities"],
            "xgb_predictions": xgb_result["predictions"],
            "xgb_probabilities": xgb_result["probabilities"],
        },
    )

    print("Random Forest Metrics:", json.dumps(rf_result["metrics"], indent=2))
    print("XGBoost Metrics:", json.dumps(xgb_result["metrics"], indent=2))


if __name__ == "__main__":
    main()
