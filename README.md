# AI Trading Research Console

An end-to-end stock market research project with:

- historical market data ingestion
- technical and regime-aware feature engineering
- walk-forward model validation
- portfolio-style backtesting
- a polished Streamlit dashboard for inspection and experimentation

This repository is designed for research and education. It does not claim to predict markets reliably or provide financial advice.

## Highlights

- Multi-symbol daily market data ingestion with `yfinance`
- Benchmark and volatility context using `SPY` and `^VIX`
- Feature set covering momentum, volatility, trend, volume, and relative strength
- Regularized logistic model with per-fold threshold calibration
- Walk-forward validation to reduce time leakage
- Trade simulation with transaction costs and position weighting
- Dashboard for metrics, strategy-vs-benchmark, signals, diagnostics, and artifacts

## Repository Structure

```text
.
├── app.py                     # Streamlit dashboard
├── requirements.txt
├── trading_ai/
│   ├── cli.py                # CLI entrypoint
│   ├── config.py             # Runtime configuration
│   ├── data.py               # Market data download and normalization
│   ├── features.py           # Feature engineering
│   ├── model.py              # Model training and walk-forward validation
│   ├── backtest.py           # Trade conversion and backtest metrics
│   └── pipeline.py           # End-to-end orchestration
└── docs/
    └── ARCHITECTURE.md       # System walkthrough
```

## Quick Start

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the CLI pipeline

```bash
python3 -m trading_ai run \
  --symbols AAPL MSFT NVDA AMZN META GOOGL TSLA \
  --start-date 2016-01-01 \
  --benchmark SPY \
  --volatility-symbol '^VIX' \
  --horizon 1 \
  --threshold 0.55 \
  --artifact-dir artifacts/dashboard
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Dashboard Overview

The frontend shows:

- current validation quality
- strategy vs benchmark performance
- monthly returns and rolling accuracy
- latest model signals by symbol
- recent active trades
- fold-by-fold diagnostics
- downloadable run artifacts

## Generated Artifacts

Each run writes a folder of artifacts:

- `metrics.json`: validation, backtest, dataset, and model metadata
- `predictions.csv`: walk-forward model predictions
- `portfolio_returns.csv`: strategy return stream and equity curve
- `trade_book.csv`: trade-level signals, weights, and outcomes
- `latest_signals.csv`: most recent model scores by symbol
- `trained_model.joblib`: fitted production model
- `training_frame.csv`: engineered training dataset for inspection

## How The Model Works

At a high level:

1. Download historical price data for the chosen symbols, benchmark, and volatility proxy.
2. Engineer trend, momentum, volatility, and market-relative features.
3. Build a rolling train/test evaluation using walk-forward splits.
4. Train a regularized logistic model on each fold.
5. Calibrate the decision threshold on the most recent part of the training window.
6. Convert probabilities into long, short, or flat signals.
7. Backtest those signals with transaction costs and confidence-based sizing.

For a deeper explanation, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Current Limitations

- Uses daily end-of-day data, not intraday execution data
- Uses `yfinance`, which is convenient but not institutional-grade
- Backtesting is simplified and does not model real execution slippage
- Improved validation accuracy does not automatically mean profitable trading
- No broker integration or live order routing is included

## Development

Basic verification:

```bash
python3 -m compileall app.py trading_ai
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for local development guidance.

## Suggested Next Steps

- add more predictive features such as fundamentals or alternative data
- improve the portfolio construction logic
- add benchmark-relative objective functions
- add tests around feature generation and walk-forward behavior
- add broker or paper-trading integration
