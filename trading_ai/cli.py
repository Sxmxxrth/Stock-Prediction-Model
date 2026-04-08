from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import DEFAULT_SYMBOLS, PipelineConfig
from .pipeline import run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI trading research pipeline with data ingestion, ensemble modeling, and backtesting."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the full research pipeline.")
    run_parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS, help="Universe of ticker symbols.")
    run_parser.add_argument("--start-date", default="2016-01-01", help="Historical data start date (YYYY-MM-DD).")
    run_parser.add_argument("--end-date", default=None, help="Historical data end date (YYYY-MM-DD).")
    run_parser.add_argument("--benchmark", default="SPY", help="Benchmark symbol.")
    run_parser.add_argument("--volatility-symbol", default="^VIX", help="Volatility proxy symbol.")
    run_parser.add_argument("--horizon", type=int, default=1, help="Prediction horizon in trading days.")
    run_parser.add_argument("--threshold", type=float, default=0.55, help="Probability threshold for trades.")
    run_parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=5.0,
        help="Round-trip cost assumption in basis points per side.",
    )
    run_parser.add_argument("--train-years", type=int, default=4, help="Rolling training window in years.")
    run_parser.add_argument("--test-months", type=int, default=3, help="Walk-forward test window in months.")
    run_parser.add_argument(
        "--min-history-days",
        type=int,
        default=126,
        help="Minimum lookback rows before a symbol becomes eligible for training.",
    )
    run_parser.add_argument("--artifact-dir", default="artifacts", help="Directory for output files.")

    return parser


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        symbols=args.symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        benchmark_symbol=args.benchmark,
        volatility_symbol=args.volatility_symbol,
        prediction_horizon=args.horizon,
        probability_threshold=args.threshold,
        transaction_cost_bps=args.transaction_cost_bps,
        train_years=args.train_years,
        test_months=args.test_months,
        min_history_days=args.min_history_days,
        artifact_dir=Path(args.artifact_dir),
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "run":
        result: Any = run_pipeline(_build_config(args))
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
