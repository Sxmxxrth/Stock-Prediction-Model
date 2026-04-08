# Architecture Overview

This project is organized as a research pipeline with a dashboard on top.

## End-to-End Flow

1. `trading_ai/data.py`
   Downloads and normalizes historical market data for symbols, benchmark, and volatility proxy.

2. `trading_ai/features.py`
   Builds the feature matrix and the forward-return target.

3. `trading_ai/model.py`
   Trains the prediction model with walk-forward validation and per-fold threshold calibration.

4. `trading_ai/backtest.py`
   Converts probabilities into trading signals and simulates a portfolio curve.

5. `trading_ai/pipeline.py`
   Orchestrates the full run and writes artifacts to disk.

6. `app.py`
   Loads artifacts and presents them in a production-style Streamlit dashboard.

## Data Layer

The data layer downloads:

- stock OHLCV history for the selected universe
- benchmark close series, usually `SPY`
- volatility series, usually `^VIX`

All downloaded frames are standardized into a consistent schema:

- `date`
- `open`
- `high`
- `low`
- `close`
- `volume`
- `symbol`

## Feature Layer

The feature engine computes:

- raw returns and log returns
- rolling volatility windows
- trend features like price vs SMA and EMA gaps
- MACD-style signal gaps
- RSI and Bollinger z-score
- ATR and intraday spread
- drawdown and volume features
- benchmark-relative strength and rolling beta
- VIX regime features
- cross-sectional momentum and volatility ranks

The target is binary:

- `1` if the forward return over the chosen horizon is positive
- `0` otherwise

## Modeling Layer

The current model is a regularized logistic regression.

Why this choice:

- stable on relatively small research datasets
- interpretable compared with heavier black-box models
- easier to validate honestly with rolling windows
- performed better than the earlier ensemble baseline in local benchmark tests

Validation approach:

- train on a rolling historical window
- test only on future unseen windows
- hold out the most recent slice of the training window to calibrate the decision threshold

This avoids the common mistake of leaking future information into training.

## Backtesting Layer

Probabilities are transformed into signals:

- `LONG` if probability is above the upper threshold
- `SHORT` if probability is below `1 - threshold`
- `FLAT` otherwise

The backtester then:

- converts confidence into weights
- applies transaction costs
- aggregates symbol returns into a portfolio return stream
- computes annualized return, volatility, Sharpe, drawdown, and hit rate

## Dashboard Layer

The dashboard is artifact-driven. It reads:

- `metrics.json`
- `predictions.csv`
- `portfolio_returns.csv`
- `trade_book.csv`
- `latest_signals.csv`

This separation is useful because:

- the pipeline can run headless from the CLI
- artifacts can be reviewed later without retraining
- the UI stays simple and fast

## Design Philosophy

This is intentionally a research console, not a live trading platform.

It optimizes for:

- reproducible experiments
- readable outputs
- quick iteration on features and validation logic

It does not yet include:

- broker connectivity
- execution scheduling
- risk engine or portfolio constraints
- live feature stores
- production monitoring
