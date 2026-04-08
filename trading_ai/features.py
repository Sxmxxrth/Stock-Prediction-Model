from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .data import MarketDataBundle


FEATURE_COLUMNS = [
    "symbol",
    "return_1d",
    "log_return_1d",
    "return_5d",
    "return_21d",
    "return_63d",
    "rolling_vol_10",
    "rolling_vol_21",
    "rolling_vol_63",
    "volatility_regime",
    "price_vs_sma_5",
    "price_vs_sma_10",
    "price_vs_sma_20",
    "price_vs_sma_50",
    "ema_gap_12_26",
    "macd_signal_gap",
    "rsi_14",
    "bb_zscore",
    "atr_14",
    "hl_spread",
    "drawdown_63",
    "volume_change_1d",
    "volume_zscore_20",
    "volume_trend_20",
    "benchmark_return_1d",
    "benchmark_return_5d",
    "benchmark_return_21d",
    "benchmark_vol_21",
    "beta_63",
    "correlation_21",
    "relative_strength_5",
    "relative_strength_21",
    "vix_close",
    "vix_return_1d",
    "vix_return_5d",
    "vix_ma_gap_10",
    "day_of_week",
    "month",
    "momentum_rank_21",
    "volatility_rank_21",
    "volume_rank_20",
]


def _safe_zscore(series: pd.Series, window: int) -> pd.Series:
    rolling_mean = series.rolling(window).mean()
    rolling_std = series.rolling(window).std()
    return (series - rolling_mean) / (rolling_std + 1e-9)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = gains.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = frame["high"] - frame["low"]
    high_close = (frame["high"] - frame["close"].shift(1)).abs()
    low_close = (frame["low"] - frame["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(period).mean()


def _build_benchmark_features(benchmark: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frame = benchmark.copy().sort_values("date").reset_index(drop=True)
    frame["benchmark_return_1d"] = frame["benchmark_close"].pct_change(1)
    frame["benchmark_return_5d"] = frame["benchmark_close"].pct_change(5)
    frame["benchmark_return_21d"] = frame["benchmark_close"].pct_change(21)
    frame["benchmark_vol_21"] = frame["benchmark_return_1d"].rolling(21).std() * np.sqrt(252)
    frame["benchmark_forward_return"] = frame["benchmark_close"].shift(-horizon) / frame["benchmark_close"] - 1.0
    return frame


def _build_volatility_features(volatility: pd.DataFrame) -> pd.DataFrame:
    frame = volatility.copy().sort_values("date").reset_index(drop=True)
    frame["vix_return_1d"] = frame["vix_close"].pct_change(1)
    frame["vix_return_5d"] = frame["vix_close"].pct_change(5)
    frame["vix_ma_gap_10"] = frame["vix_close"] / frame["vix_close"].rolling(10).mean() - 1.0
    return frame


def _engineer_symbol_features(symbol_frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frame = symbol_frame.copy().sort_values("date").reset_index(drop=True)
    close = frame["close"]
    returns = close.pct_change(1)

    frame["return_1d"] = returns
    frame["log_return_1d"] = np.log(close).diff()
    frame["return_5d"] = close.pct_change(5)
    frame["return_21d"] = close.pct_change(21)
    frame["return_63d"] = close.pct_change(63)

    frame["rolling_vol_10"] = returns.rolling(10).std() * np.sqrt(252)
    frame["rolling_vol_21"] = returns.rolling(21).std() * np.sqrt(252)
    frame["rolling_vol_63"] = returns.rolling(63).std() * np.sqrt(252)
    frame["volatility_regime"] = frame["rolling_vol_10"] / (frame["rolling_vol_63"] + 1e-9)

    frame["price_vs_sma_5"] = close / close.rolling(5).mean() - 1.0
    frame["price_vs_sma_10"] = close / close.rolling(10).mean() - 1.0
    frame["price_vs_sma_20"] = close / close.rolling(20).mean() - 1.0
    frame["price_vs_sma_50"] = close / close.rolling(50).mean() - 1.0

    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    frame["ema_gap_12_26"] = ema_fast / (ema_slow + 1e-9) - 1.0
    frame["macd_signal_gap"] = macd - macd_signal
    frame["rsi_14"] = _rsi(close, 14)
    frame["bb_zscore"] = _safe_zscore(close, 20)
    frame["atr_14"] = _atr(frame, 14)
    frame["hl_spread"] = (frame["high"] - frame["low"]) / (frame["close"] + 1e-9)
    frame["drawdown_63"] = close / close.rolling(63).max() - 1.0

    volume = frame["volume"].replace(0, np.nan)
    frame["volume_change_1d"] = volume.pct_change(1)
    frame["volume_zscore_20"] = _safe_zscore(volume, 20)
    frame["volume_trend_20"] = volume / volume.rolling(20).mean() - 1.0

    frame["beta_63"] = returns.rolling(63).cov(frame["benchmark_return_1d"]) / (
        frame["benchmark_return_1d"].rolling(63).var() + 1e-9
    )
    frame["correlation_21"] = returns.rolling(21).corr(frame["benchmark_return_1d"])
    frame["relative_strength_5"] = frame["return_5d"] - frame["benchmark_return_5d"]
    frame["relative_strength_21"] = frame["return_21d"] - frame["benchmark_return_21d"]

    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["month"] = frame["date"].dt.month
    frame["forward_return"] = close.shift(-horizon) / close - 1.0
    frame["excess_forward_return"] = frame["forward_return"] - frame["benchmark_forward_return"]
    frame["target"] = np.where(frame["forward_return"].notna(), (frame["forward_return"] > 0).astype(int), np.nan)
    return frame


def build_feature_frame(
    market_data: MarketDataBundle,
    horizon: int,
    min_history_days: int,
) -> Tuple[pd.DataFrame, List[str]]:
    benchmark_features = _build_benchmark_features(market_data.benchmark, horizon)
    volatility_features = _build_volatility_features(market_data.volatility)

    merged = (
        market_data.prices.merge(benchmark_features, on="date", how="left")
        .merge(volatility_features, on="date", how="left")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )

    feature_frames = []
    for _, symbol_frame in merged.groupby("symbol", sort=False):
        engineered = _engineer_symbol_features(symbol_frame, horizon)
        enough_history = engineered.groupby("symbol").cumcount() >= min_history_days
        feature_frames.append(engineered.loc[enough_history].copy())

    feature_frame = pd.concat(feature_frames, ignore_index=True)
    feature_frame["momentum_rank_21"] = feature_frame.groupby("date")["return_21d"].rank(pct=True)
    feature_frame["volatility_rank_21"] = feature_frame.groupby("date")["rolling_vol_21"].rank(pct=True)
    feature_frame["volume_rank_20"] = feature_frame.groupby("date")["volume_trend_20"].rank(pct=True)

    feature_frame = feature_frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    feature_frame = feature_frame.replace([np.inf, -np.inf], np.nan)
    return feature_frame, list(FEATURE_COLUMNS)
