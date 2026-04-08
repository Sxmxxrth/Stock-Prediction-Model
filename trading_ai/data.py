from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd
import yfinance as yf

from .config import PipelineConfig


PRICE_COLUMNS = ["date", "open", "high", "low", "close", "volume", "symbol"]


@dataclass
class MarketDataBundle:
    prices: pd.DataFrame
    benchmark: pd.DataFrame
    volatility: pd.DataFrame


def _standardize_price_frame(raw_frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw_frame.empty:
        raise ValueError(f"No data returned for symbol '{symbol}'.")

    frame = raw_frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [str(column[0]) for column in frame.columns.to_flat_index()]
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
    frame = frame.reset_index()
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]

    if "date" not in frame.columns:
        if "datetime" in frame.columns:
            frame = frame.rename(columns={"datetime": "date"})
        else:
            raise ValueError(f"Could not find a date column for symbol '{symbol}'.")

    required_columns = {"open", "high", "low", "close", "volume"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing columns for symbol '{symbol}': {sorted(missing_columns)}")

    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None)
    frame["symbol"] = symbol
    frame = frame[PRICE_COLUMNS].sort_values("date").reset_index(drop=True)
    return frame


def download_symbol_history(symbol: str, start_date: str, end_date: str | None) -> pd.DataFrame:
    raw_frame = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    return _standardize_price_frame(raw_frame, symbol)


def download_market_data(config: PipelineConfig) -> MarketDataBundle:
    cache: Dict[str, pd.DataFrame] = {}
    symbols_to_fetch = list(
        dict.fromkeys(
            [*config.normalized_symbols(), config.benchmark_symbol.upper(), config.volatility_symbol.upper()]
        )
    )

    for symbol in symbols_to_fetch:
        cache[symbol] = download_symbol_history(symbol, config.start_date, config.end_date)

    prices = pd.concat([cache[symbol] for symbol in config.normalized_symbols()], ignore_index=True)
    benchmark = cache[config.benchmark_symbol.upper()][["date", "close"]].rename(
        columns={"close": "benchmark_close"}
    )
    volatility = cache[config.volatility_symbol.upper()][["date", "close"]].rename(
        columns={"close": "vix_close"}
    )

    return MarketDataBundle(
        prices=prices.sort_values(["symbol", "date"]).reset_index(drop=True),
        benchmark=benchmark.sort_values("date").reset_index(drop=True),
        volatility=volatility.sort_values("date").reset_index(drop=True),
    )
