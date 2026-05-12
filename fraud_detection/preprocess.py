from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]
DROP_COLUMNS = ["nameOrig", "nameDest"]
TARGET_COLUMN = "isFraud"
RANDOM_STATE = 42


def _validate_columns(df: pd.DataFrame) -> None:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    work_df = df.copy()
    work_df["errorBalanceOrig"] = (
        work_df["oldbalanceOrg"] + work_df["amount"] - work_df["newbalanceOrig"]
    )
    work_df["errorBalanceDest"] = (
        work_df["oldbalanceDest"] - work_df["amount"] - work_df["newbalanceDest"]
    )
    return work_df


def transform_features(df: pd.DataFrame, expected_columns: list[str] | None = None) -> pd.DataFrame:
    _validate_columns(df)
    work_df = _feature_engineering(df)
    work_df = work_df.drop(columns=DROP_COLUMNS)
    if TARGET_COLUMN in work_df.columns:
        work_df = work_df.drop(columns=[TARGET_COLUMN])
    work_df = pd.get_dummies(work_df, columns=["type"], prefix="type")
    if expected_columns is not None:
        work_df = work_df.reindex(columns=expected_columns, fill_value=0)
    return work_df


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    data_df = pd.read_csv(data_path, low_memory=False)
    _validate_columns(data_df)
    numeric_cols = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        TARGET_COLUMN,
    ]
    for col in numeric_cols:
        data_df[col] = pd.to_numeric(data_df[col], errors="coerce")
    data_df = data_df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    return data_df


def preprocess_for_training(
    data_path: str | Path,
    scaler_path: str | Path,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Dict[str, object]:
    data_df = load_dataset(data_path)
    labels = data_df[TARGET_COLUMN].astype(int)
    features = transform_features(data_df)
    feature_columns = list(features.columns)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    smote = SMOTE(random_state=random_state)
    x_train_resampled, y_train_resampled = smote.fit_resample(x_train, y_train)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_resampled)
    x_test_scaled = scaler.transform(x_test)

    scaler_path = Path(scaler_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    return {
        "x_train": x_train_scaled,
        "y_train": y_train_resampled,
        "x_test": x_test_scaled,
        "y_test": y_test.to_numpy(),
        "feature_columns": feature_columns,
        "raw_test": x_test.reset_index(drop=True),
    }


def preprocess_for_inference(
    inference_df: pd.DataFrame, scaler: StandardScaler, feature_columns: list[str]
) -> Tuple[pd.DataFrame, object]:
    transformed_df = transform_features(inference_df, expected_columns=feature_columns)
    scaled_array = scaler.transform(transformed_df)
    return transformed_df, scaled_array
