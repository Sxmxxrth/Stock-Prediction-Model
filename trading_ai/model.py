from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import PipelineConfig


MODEL_META_COLUMNS = [
    "date",
    "symbol",
    "close",
    "forward_return",
    "benchmark_forward_return",
    "excess_forward_return",
    "target",
]
MODEL_FAMILY = "Regularized logistic regression"
MODEL_NOTES = "Walk-forward threshold calibration on the most recent 20% of each training window."
DEFAULT_DECISION_THRESHOLD = 0.5
CALIBRATION_THRESHOLD_GRID = np.arange(0.42, 0.60, 0.01)
MIN_CALIBRATION_DATES = 30


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame
    fold_metrics: List[Dict[str, float]]
    overall_metrics: Dict[str, float]


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _scaled_preprocessor(feature_columns: List[str]) -> ColumnTransformer:
    numeric_features = [column for column in feature_columns if column != "symbol"]
    categorical_features = ["symbol"]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", _one_hot_encoder()),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def _tree_preprocessor(feature_columns: List[str]) -> ColumnTransformer:
    numeric_features = [column for column in feature_columns if column != "symbol"]
    categorical_features = ["symbol"]

    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", _one_hot_encoder()),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def build_prediction_model(feature_columns: List[str], random_state: int) -> BaseEstimator:
    return Pipeline(
        steps=[
            ("preprocess", _scaled_preprocessor(feature_columns)),
            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    C=3.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_ensemble_model(feature_columns: List[str], random_state: int) -> BaseEstimator:
    # Compatibility alias for callers created before the model simplification.
    return build_prediction_model(feature_columns, random_state)


def _classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if pd.Series(y_true).nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def _split_calibration_window(train_frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    unique_dates = pd.Index(pd.to_datetime(sorted(train_frame["date"].unique())))
    if len(unique_dates) <= MIN_CALIBRATION_DATES + 20:
        return train_frame.copy(), train_frame.copy()

    calibration_start = pd.Timestamp(train_frame["date"].quantile(0.8))
    core_train = train_frame.loc[train_frame["date"] < calibration_start].copy()
    calibration = train_frame.loc[train_frame["date"] >= calibration_start].copy()

    if core_train.empty or calibration.empty:
        return train_frame.copy(), train_frame.copy()
    if core_train["target"].nunique() < 2 or calibration["target"].nunique() < 2:
        return train_frame.copy(), train_frame.copy()

    return core_train, calibration


def _calibrate_decision_threshold(
    feature_columns: List[str],
    calibration_train: pd.DataFrame,
    calibration_frame: pd.DataFrame,
    random_state: int,
) -> float:
    if calibration_train.equals(calibration_frame):
        return DEFAULT_DECISION_THRESHOLD

    model = build_prediction_model(feature_columns, random_state)
    model.fit(calibration_train[feature_columns], calibration_train["target"].astype(int))

    probabilities = model.predict_proba(calibration_frame[feature_columns])[:, 1]
    scores = []
    y_true = calibration_frame["target"].astype(int)
    for threshold in CALIBRATION_THRESHOLD_GRID:
        accuracy = accuracy_score(y_true, (probabilities >= threshold).astype(int))
        scores.append((accuracy, -abs(threshold - DEFAULT_DECISION_THRESHOLD), float(threshold)))

    _, _, best_threshold = max(scores)
    return float(best_threshold)


def walk_forward_validation(
    feature_frame: pd.DataFrame,
    feature_columns: List[str],
    config: PipelineConfig,
) -> WalkForwardResult:
    frame = feature_frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    unique_dates = pd.Index(pd.to_datetime(sorted(frame["date"].unique())))
    split_start = unique_dates.min() + pd.DateOffset(years=config.train_years)

    fold_predictions = []
    fold_metrics: List[Dict[str, float]] = []
    fold_number = 0

    while split_start <= unique_dates.max():
        train_start = split_start - pd.DateOffset(years=config.train_years)
        test_end = split_start + pd.DateOffset(months=config.test_months) - pd.Timedelta(days=1)

        train_mask = (frame["date"] >= train_start) & (frame["date"] < split_start)
        test_mask = (frame["date"] >= split_start) & (frame["date"] <= test_end)

        if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0:
            split_start += pd.DateOffset(months=config.test_months)
            continue

        train_target = frame.loc[train_mask, "target"].astype(int)
        if train_target.nunique() < 2:
            split_start += pd.DateOffset(months=config.test_months)
            continue

        train_frame = frame.loc[train_mask].copy()
        calibration_train, calibration_frame = _split_calibration_window(train_frame)
        decision_threshold = _calibrate_decision_threshold(
            feature_columns=feature_columns,
            calibration_train=calibration_train,
            calibration_frame=calibration_frame,
            random_state=config.random_state,
        )

        model = build_prediction_model(feature_columns, config.random_state)
        model.fit(frame.loc[train_mask, feature_columns], train_target)

        test_features = frame.loc[test_mask, feature_columns]
        probabilities = model.predict_proba(test_features)[:, 1]
        predicted_class = (probabilities >= decision_threshold).astype(int)

        prediction_slice = frame.loc[test_mask, MODEL_META_COLUMNS].copy()
        prediction_slice["probability_up"] = probabilities
        prediction_slice["predicted_target"] = predicted_class
        prediction_slice["decision_threshold"] = decision_threshold
        prediction_slice["fold"] = fold_number
        fold_predictions.append(prediction_slice)

        fold_metric = _classification_metrics(
            frame.loc[test_mask, "target"].astype(int),
            predicted_class,
            probabilities,
        )
        fold_metric.update(
            {
                "fold": float(fold_number),
                "train_rows": float(train_mask.sum()),
                "test_rows": float(test_mask.sum()),
                "decision_threshold": float(decision_threshold),
            }
        )
        fold_metrics.append(fold_metric)

        fold_number += 1
        split_start += pd.DateOffset(months=config.test_months)

    if not fold_predictions:
        raise ValueError(
            "Walk-forward validation produced no folds. Try using more history or a shorter training window."
        )

    predictions = pd.concat(fold_predictions, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    overall_metrics = _classification_metrics(
        predictions["target"].astype(int),
        predictions["predicted_target"].astype(int).to_numpy(),
        predictions["probability_up"].to_numpy(),
    )

    return WalkForwardResult(
        predictions=predictions,
        fold_metrics=fold_metrics,
        overall_metrics=overall_metrics,
    )


def fit_final_model(
    feature_frame: pd.DataFrame,
    feature_columns: List[str],
    config: PipelineConfig,
) -> BaseEstimator:
    model = build_prediction_model(feature_columns, config.random_state)
    model.fit(feature_frame[feature_columns], feature_frame["target"].astype(int))
    return model


def score_frame(model: BaseEstimator, frame: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    output = frame[["date", "symbol", "close"]].copy()
    output["probability_up"] = model.predict_proba(frame[feature_columns])[:, 1]
    return output.sort_values(["probability_up", "symbol"], ascending=[False, True]).reset_index(drop=True)
