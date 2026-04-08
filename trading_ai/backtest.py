from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


SIGNAL_LABELS = {1: "LONG", 0: "FLAT", -1: "SHORT"}


@dataclass
class BacktestResult:
    trade_book: pd.DataFrame
    portfolio_curve: pd.DataFrame
    summary: Dict[str, float]


def probability_to_signal(probability: pd.Series, threshold: float) -> pd.Series:
    return pd.Series(
        np.where(
            probability >= threshold,
            1,
            np.where(probability <= (1.0 - threshold), -1, 0),
        ),
        index=probability.index,
    )


def run_backtest(
    prediction_frame: pd.DataFrame,
    threshold: float,
    transaction_cost_bps: float,
    prediction_horizon: int,
) -> BacktestResult:
    trade_book = prediction_frame.copy().sort_values(["date", "symbol"]).reset_index(drop=True)
    trade_book["signal"] = probability_to_signal(trade_book["probability_up"], threshold)
    trade_book["signal_label"] = trade_book["signal"].map(SIGNAL_LABELS)
    trade_book["confidence"] = (trade_book["probability_up"] - 0.5).abs() * 2.0
    trade_book["raw_weight"] = np.where(trade_book["signal"] != 0, trade_book["confidence"], 0.0)

    total_confidence = trade_book.groupby("date")["raw_weight"].transform("sum")
    trade_book["weight"] = np.where(
        total_confidence > 0,
        trade_book["signal"] * trade_book["raw_weight"] / total_confidence,
        0.0,
    )

    round_trip_cost = transaction_cost_bps / 10000.0 * 2.0
    trade_book["gross_return"] = trade_book["weight"] * trade_book["forward_return"]
    trade_book["transaction_cost"] = np.abs(trade_book["weight"]) * round_trip_cost
    trade_book["net_return"] = trade_book["gross_return"] - trade_book["transaction_cost"]

    portfolio_curve = (
        trade_book.groupby("date")
        .agg(
            strategy_return=("net_return", "sum"),
            gross_return=("gross_return", "sum"),
            turnover=("weight", lambda values: float(np.abs(values).sum())),
            active_trades=("signal", lambda values: int(np.count_nonzero(values))),
        )
        .reset_index()
        .sort_values("date")
    )
    portfolio_curve["equity_curve"] = (1.0 + portfolio_curve["strategy_return"]).cumprod()

    annualization_factor = max(252.0 / float(prediction_horizon), 1.0)
    strategy_std = float(portfolio_curve["strategy_return"].std(ddof=0))
    sharpe = 0.0
    if strategy_std > 0:
        sharpe = float(portfolio_curve["strategy_return"].mean() / strategy_std * np.sqrt(annualization_factor))

    rolling_peak = portfolio_curve["equity_curve"].cummax()
    drawdown = portfolio_curve["equity_curve"] / rolling_peak - 1.0
    total_return = float(portfolio_curve["equity_curve"].iloc[-1] - 1.0)
    annualized_return = float(
        portfolio_curve["equity_curve"].iloc[-1] ** (annualization_factor / max(len(portfolio_curve), 1)) - 1.0
    )

    active_trades = trade_book.loc[trade_book["signal"] != 0].copy()
    trade_hit_rate = 0.0
    if not active_trades.empty:
        trade_hit_rate = float(
            (
                ((active_trades["signal"] == 1) & (active_trades["forward_return"] > 0))
                | ((active_trades["signal"] == -1) & (active_trades["forward_return"] < 0))
            ).mean()
        )

    summary = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": float(strategy_std * np.sqrt(annualization_factor)),
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
        "trade_hit_rate": trade_hit_rate,
        "avg_active_trades": float(portfolio_curve["active_trades"].mean()),
        "avg_daily_turnover": float(portfolio_curve["turnover"].mean()),
    }

    return BacktestResult(
        trade_book=trade_book,
        portfolio_curve=portfolio_curve,
        summary=summary,
    )
