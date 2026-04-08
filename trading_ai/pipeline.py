from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from .backtest import SIGNAL_LABELS, probability_to_signal, run_backtest
from .config import PipelineConfig
from .data import download_market_data
from .features import build_feature_frame
from .model import MODEL_FAMILY, MODEL_NOTES, fit_final_model, score_frame, walk_forward_validation


ProgressCallback = Callable[[str, str, float], None]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _latest_rows(feature_frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    latest = (
        feature_frame.dropna(subset=feature_columns)
        .sort_values(["symbol", "date"])
        .groupby("symbol", as_index=False)
        .tail(1)
        .copy()
    )
    return latest.sort_values(["date", "symbol"]).reset_index(drop=True)


def _notify(progress_callback: Optional[ProgressCallback], stage: str, message: str, progress: float) -> None:
    if progress_callback is not None:
        progress_callback(stage, message, progress)


def run_pipeline(
    config: PipelineConfig,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    _notify(progress_callback, "setup", "Preparing artifact directory.", 0.05)
    config.ensure_artifact_dir()

    _notify(progress_callback, "download", "Downloading market and benchmark data.", 0.12)
    market_data = download_market_data(config)
    _notify(progress_callback, "features", "Building technical and regime features.", 0.3)
    feature_frame, feature_columns = build_feature_frame(
        market_data=market_data,
        horizon=config.prediction_horizon,
        min_history_days=config.min_history_days,
    )

    training_frame = feature_frame.dropna(subset=feature_columns + ["target"]).copy()
    if training_frame.empty:
        raise ValueError("No training rows available after feature engineering.")

    _notify(progress_callback, "validation", "Running walk-forward validation.", 0.5)
    walk_forward = walk_forward_validation(training_frame, feature_columns, config)
    _notify(progress_callback, "backtest", "Converting predictions into portfolio trades.", 0.68)
    backtest = run_backtest(
        walk_forward.predictions,
        threshold=config.probability_threshold,
        transaction_cost_bps=config.transaction_cost_bps,
        prediction_horizon=config.prediction_horizon,
    )

    _notify(progress_callback, "fit", "Fitting the final model on the full dataset.", 0.8)
    final_model = fit_final_model(training_frame, feature_columns, config)
    latest_frame = _latest_rows(feature_frame, feature_columns)
    _notify(progress_callback, "signals", "Scoring the latest symbol signals.", 0.88)
    latest_signals = score_frame(final_model, latest_frame, feature_columns)
    latest_signals["signal"] = probability_to_signal(
        latest_signals["probability_up"], config.probability_threshold
    )
    latest_signals["signal_label"] = latest_signals["signal"].map(SIGNAL_LABELS)
    latest_signals["confidence"] = (latest_signals["probability_up"] - 0.5).abs() * 2.0

    metrics = {
        "config": config.as_dict(),
        "validation": {
            "overall": walk_forward.overall_metrics,
            "folds": walk_forward.fold_metrics,
        },
        "model": {
            "family": MODEL_FAMILY,
            "notes": MODEL_NOTES,
        },
        "backtest": backtest.summary,
        "dataset": {
            "rows": int(len(training_frame)),
            "symbols": config.normalized_symbols(),
            "date_min": training_frame["date"].min(),
            "date_max": training_frame["date"].max(),
        },
    }

    artifact_dir = config.artifact_dir
    _notify(progress_callback, "persist", "Saving artifacts for the dashboard.", 0.94)
    walk_forward.predictions.to_csv(artifact_dir / "predictions.csv", index=False)
    backtest.trade_book.to_csv(artifact_dir / "trade_book.csv", index=False)
    backtest.portfolio_curve.to_csv(artifact_dir / "portfolio_returns.csv", index=False)
    latest_signals.to_csv(artifact_dir / "latest_signals.csv", index=False)
    training_frame.to_csv(artifact_dir / "training_frame.csv", index=False)

    with (artifact_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, default=_json_default)

    joblib.dump(
        {
            "model": final_model,
            "feature_columns": feature_columns,
            "config": config.as_dict(),
        },
        artifact_dir / "trained_model.joblib",
    )

    _notify(progress_callback, "complete", "Research run complete.", 1.0)
    return {
        "artifact_dir": str(artifact_dir.resolve()),
        "validation_metrics": walk_forward.overall_metrics,
        "backtest_metrics": backtest.summary,
        "latest_signals": latest_signals.to_dict(orient="records"),
    }
