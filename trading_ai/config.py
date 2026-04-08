from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]


@dataclass
class PipelineConfig:
    symbols: List[str]
    start_date: str = "2016-01-01"
    end_date: Optional[str] = None
    benchmark_symbol: str = "SPY"
    volatility_symbol: str = "^VIX"
    prediction_horizon: int = 1
    probability_threshold: float = 0.55
    transaction_cost_bps: float = 5.0
    train_years: int = 4
    test_months: int = 3
    min_history_days: int = 126
    random_state: int = 42
    artifact_dir: Path = field(default_factory=lambda: Path("artifacts"))

    def normalized_symbols(self) -> List[str]:
        seen = set()
        normalized = []
        for symbol in self.symbols:
            clean_symbol = symbol.strip().upper()
            if clean_symbol and clean_symbol not in seen:
                seen.add(clean_symbol)
                normalized.append(clean_symbol)
        return normalized

    def ensure_artifact_dir(self) -> None:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["artifact_dir"] = str(self.artifact_dir)
        payload["symbols"] = self.normalized_symbols()
        return payload
