# Contributing

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Recommended Workflow

1. Make changes in small, focused commits.
2. Keep the dashboard and CLI both working.
3. Prefer improving validation honesty over chasing optimistic results.
4. Document meaningful model or workflow changes in `README.md`.

## Verification

Run this before committing:

```bash
python3 -m compileall app.py trading_ai
```

If you change the model or pipeline logic, also run a smoke check:

```bash
source .venv/bin/activate
python -m trading_ai run --symbols AAPL MSFT NVDA --start-date 2020-01-01 --benchmark SPY --volatility-symbol '^VIX' --horizon 1 --train-years 2 --test-months 6 --artifact-dir artifacts/dev_smoke
```

## Code Guidelines

- keep features and validation time-series safe
- avoid hidden data leakage
- prefer readable research code over premature abstraction
- update docs when behavior changes
- treat backtest improvements skeptically until validated
