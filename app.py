from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from trading_ai.config import DEFAULT_SYMBOLS, PipelineConfig
from trading_ai.pipeline import run_pipeline


DEFAULT_ARTIFACT_CANDIDATES = [
    "artifacts/dashboard",
    "artifacts/improved_smoke_v2",
    "artifacts/dashboard_smoke",
    "artifacts/smoke",
]
STAGE_LABELS = {
    "setup": "Setup",
    "download": "Data",
    "features": "Features",
    "validation": "Validation",
    "backtest": "Backtest",
    "fit": "Training",
    "signals": "Signals",
    "persist": "Artifacts",
    "complete": "Complete",
}
SIGNAL_COLORS = {"LONG": "#0f766e", "FLAT": "#64748b", "SHORT": "#b45309"}


def find_default_artifact_dir() -> str:
    for candidate in DEFAULT_ARTIFACT_CANDIDATES:
        if (Path(candidate) / "metrics.json").exists():
            return candidate
    return DEFAULT_ARTIFACT_CANDIDATES[0]


def configure_page() -> None:
    st.set_page_config(
        page_title="Trading Research Console",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --bg: #eef2f7;
            --bg-soft: #f8fafc;
            --surface: rgba(255, 255, 255, 0.92);
            --surface-strong: rgba(255, 255, 255, 0.98);
            --surface-dark: rgba(15, 23, 42, 0.92);
            --text: #0f172a;
            --muted: #475569;
            --line: rgba(15, 23, 42, 0.08);
            --line-strong: rgba(15, 23, 42, 0.12);
            --accent: #1d4ed8;
            --accent-soft: rgba(29, 78, 216, 0.1);
            --positive: #0f766e;
            --positive-soft: rgba(15, 118, 110, 0.1);
            --negative: #b91c1c;
            --negative-soft: rgba(185, 28, 28, 0.1);
            --warning: #b45309;
            --warning-soft: rgba(180, 83, 9, 0.12);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(29, 78, 216, 0.10), transparent 34%),
                radial-gradient(circle at top right, rgba(15, 118, 110, 0.08), transparent 30%),
                linear-gradient(180deg, #f7faff 0%, #edf2f8 100%);
            color: var(--text);
            font-family: "IBM Plex Sans", "Avenir Next", sans-serif;
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(10, 18, 32, 0.98) 0%, rgba(15, 23, 42, 0.98) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        h1, h2, h3 {
            font-family: "Space Grotesk", "Avenir Next", sans-serif;
            letter-spacing: -0.03em;
            color: var(--text);
        }

        .hero-shell {
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.96) 0%, rgba(241, 245, 249, 0.92) 52%, rgba(233, 243, 255, 0.92) 100%);
            border: 1px solid rgba(29, 78, 216, 0.10);
            border-radius: 28px;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 20px 55px rgba(15, 23, 42, 0.08);
            margin-bottom: 1rem;
        }

        .hero-eyebrow {
            font-size: 0.76rem;
            letter-spacing: 0.16em;
            font-weight: 700;
            text-transform: uppercase;
            color: var(--accent);
            margin-bottom: 0.65rem;
        }

        .hero-title {
            font-size: 2.35rem;
            line-height: 1.02;
            margin: 0;
        }

        .hero-copy {
            color: var(--muted);
            max-width: 62rem;
            margin: 0.9rem 0 0 0;
            font-size: 1rem;
            line-height: 1.55;
        }

        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            border-radius: 999px;
            padding: 0.38rem 0.75rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--muted);
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid var(--line);
        }

        .health-pill {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.42rem 0.78rem;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .health-pill.positive {
            background: var(--positive-soft);
            color: var(--positive);
        }

        .health-pill.warning {
            background: var(--warning-soft);
            color: var(--warning);
        }

        .health-pill.negative {
            background: var(--negative-soft);
            color: var(--negative);
        }

        .metric-card {
            background: var(--surface-strong);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            min-height: 138px;
            box-shadow: 0 16px 40px rgba(15, 23, 42, 0.06);
        }

        .metric-card.positive {
            border-top: 4px solid var(--positive);
        }

        .metric-card.negative {
            border-top: 4px solid var(--negative);
        }

        .metric-card.neutral {
            border-top: 4px solid var(--accent);
        }

        .metric-label {
            font-size: 0.76rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            font-weight: 700;
            color: #64748b;
            margin-bottom: 0.45rem;
        }

        .metric-value {
            font-family: "Space Grotesk", sans-serif;
            font-size: 2rem;
            line-height: 1.04;
            color: var(--text);
            margin-bottom: 0.35rem;
        }

        .metric-note {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.45;
            margin: 0;
        }

        .section-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 24px;
            padding: 1rem 1.1rem;
            box-shadow: 0 18px 48px rgba(15, 23, 42, 0.06);
        }

        .section-title {
            margin-top: 0;
            margin-bottom: 0.2rem;
        }

        .section-copy {
            color: var(--muted);
            margin-top: 0;
            margin-bottom: 0.9rem;
            font-size: 0.94rem;
        }

        .status-board {
            background: var(--surface-dark);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            box-shadow: 0 18px 36px rgba(15, 23, 42, 0.18);
            margin: 0.35rem 0 1rem 0;
        }

        .status-entry {
            color: rgba(226, 232, 240, 0.92);
            margin: 0.24rem 0;
            font-size: 0.92rem;
        }

        .status-entry strong {
            color: #93c5fd;
        }

        .artifact-row {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.75rem;
        }

        .artifact-name {
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.12rem;
        }

        .artifact-meta {
            color: var(--muted);
            font-size: 0.9rem;
            margin: 0;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.8);
            border: 1px solid var(--line);
            border-radius: 999px;
            padding: 0.45rem 1rem;
        }

        .stTabs [aria-selected="true"] {
            border-color: rgba(29, 78, 216, 0.3) !important;
            background: rgba(29, 78, 216, 0.1) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def parse_symbols(text: str) -> List[str]:
    cleaned = []
    seen = set()
    for raw_symbol in text.replace("\n", ",").split(","):
        symbol = raw_symbol.strip().upper()
        if symbol and symbol not in seen:
            seen.add(symbol)
            cleaned.append(symbol)
    return cleaned or list(DEFAULT_SYMBOLS)


def format_percent(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def format_number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def metric_card(label: str, value: str, note: str, tone: str = "neutral") -> None:
    st.markdown(
        f"""
        <div class="metric-card {tone}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <p class="metric-note">{note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_dashboard_data(artifact_dir: Path) -> Dict[str, object] | None:
    metrics_path = artifact_dir / "metrics.json"
    if not metrics_path.exists():
        return None

    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)

    payload: Dict[str, object] = {
        "artifact_dir": artifact_dir,
        "metrics": metrics,
        "last_updated": datetime.fromtimestamp(metrics_path.stat().st_mtime),
    }
    csv_specs = {
        "latest_signals": "latest_signals.csv",
        "portfolio_returns": "portfolio_returns.csv",
        "predictions": "predictions.csv",
        "trade_book": "trade_book.csv",
    }
    for key, filename in csv_specs.items():
        path = artifact_dir / filename
        if path.exists():
            payload[key] = pd.read_csv(path, parse_dates=["date"])
    return payload


def format_bytes(size: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def style_figure(figure: go.Figure, height: int, yaxis_tickformat: str | None = None) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 16, "r": 16, "t": 24, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.58)",
        font={"family": "IBM Plex Sans, sans-serif", "color": "#0f172a"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(15, 23, 42, 0.12)")
    figure.update_yaxes(
        showgrid=True,
        gridcolor="rgba(15, 23, 42, 0.08)",
        zeroline=False,
        linecolor="rgba(15, 23, 42, 0.12)",
    )
    if yaxis_tickformat is not None:
        figure.update_yaxes(tickformat=yaxis_tickformat)
    return figure


def build_strategy_comparison_chart(
    portfolio_returns: pd.DataFrame,
    predictions: pd.DataFrame,
) -> go.Figure:
    benchmark_curve = (
        predictions.sort_values("date")
        .groupby("date", as_index=False)["benchmark_forward_return"]
        .first()
        .rename(columns={"benchmark_forward_return": "benchmark_return"})
    )
    benchmark_curve["benchmark_equity"] = (1.0 + benchmark_curve["benchmark_return"]).cumprod()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=portfolio_returns["date"],
            y=portfolio_returns["equity_curve"],
            mode="lines",
            name="Strategy",
            line={"color": "#1d4ed8", "width": 3},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=benchmark_curve["date"],
            y=benchmark_curve["benchmark_equity"],
            mode="lines",
            name="Benchmark",
            line={"color": "#94a3b8", "width": 2, "dash": "dot"},
        )
    )
    figure.update_layout(xaxis_title="Date", yaxis_title="Growth Of $1")
    return style_figure(figure, height=360)


def build_monthly_return_chart(portfolio_returns: pd.DataFrame) -> go.Figure:
    monthly = portfolio_returns.copy()
    monthly["month"] = monthly["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        monthly.groupby("month", as_index=False)["strategy_return"]
        .apply(lambda series: (1.0 + series).prod() - 1.0)
        .rename(columns={"strategy_return": "monthly_return"})
    )
    monthly["tone"] = monthly["monthly_return"].apply(lambda value: "#0f766e" if value >= 0 else "#b91c1c")
    figure = go.Figure(
        go.Bar(
            x=monthly["month"],
            y=monthly["monthly_return"],
            marker={"color": monthly["tone"]},
            hovertemplate="%{x|%b %Y}<br>%{y:.2%}<extra></extra>",
        )
    )
    figure.update_layout(xaxis_title="Month", yaxis_title="Monthly Return")
    return style_figure(figure, height=320, yaxis_tickformat=".0%")


def build_signal_chart(latest_signals: pd.DataFrame) -> go.Figure:
    frame = latest_signals.copy().sort_values("probability_up", ascending=True)
    colors = frame["signal_label"].map(SIGNAL_COLORS).fillna("#64748b")
    figure = go.Figure(
        go.Bar(
            x=frame["probability_up"],
            y=frame["symbol"],
            orientation="h",
            marker={"color": colors},
            text=[f"{value:.1%}" for value in frame["probability_up"]],
            textposition="outside",
            hovertemplate="%{y}<br>Probability: %{x:.2%}<extra></extra>",
        )
    )
    figure.update_layout(xaxis_title="Probability Of Going Up", yaxis_title="")
    figure.update_xaxes(range=[0, 1], tickformat=".0%")
    return style_figure(figure, height=max(300, 52 * len(frame)))


def build_fold_chart(metrics: Dict[str, object]) -> go.Figure:
    folds = pd.DataFrame(metrics["validation"]["folds"])
    melted = folds.melt(
        id_vars=["fold"],
        value_vars=["accuracy", "f1", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    figure = px.bar(
        melted,
        x="fold",
        y="score",
        color="metric",
        barmode="group",
        color_discrete_map={"accuracy": "#1d4ed8", "f1": "#0f766e", "roc_auc": "#b45309"},
        labels={"fold": "Fold", "score": "Score", "metric": "Metric"},
    )
    figure.update_layout(yaxis_range=[0, 1])
    return style_figure(figure, height=320)


def build_rolling_accuracy_chart(predictions: pd.DataFrame) -> go.Figure:
    frame = predictions.copy().sort_values("date")
    frame["correct"] = (frame["target"].astype(int) == frame["predicted_target"].astype(int)).astype(float)
    by_date = frame.groupby("date", as_index=False)["correct"].mean()
    by_date["rolling_accuracy"] = by_date["correct"].rolling(60, min_periods=20).mean()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=by_date["date"],
            y=by_date["rolling_accuracy"],
            mode="lines",
            name="60-Day Rolling Accuracy",
            line={"color": "#0f766e", "width": 3},
        )
    )
    figure.add_hline(y=0.5, line_width=1, line_dash="dash", line_color="#94a3b8")
    figure.update_layout(xaxis_title="Date", yaxis_title="Accuracy")
    return style_figure(figure, height=320, yaxis_tickformat=".0%")


def build_trade_distribution_chart(trade_book: pd.DataFrame) -> go.Figure:
    active_trades = trade_book.loc[trade_book["signal"] != 0].copy()
    figure = px.histogram(
        active_trades,
        x="net_return",
        nbins=40,
        color_discrete_sequence=["#1d4ed8"],
        labels={"net_return": "Net Return"},
    )
    figure.update_layout(xaxis_title="Net Return", yaxis_title="Trades")
    return style_figure(figure, height=340, yaxis_tickformat=None)


def build_activity_chart(portfolio_returns: pd.DataFrame) -> go.Figure:
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Bar(
            x=portfolio_returns["date"],
            y=portfolio_returns["active_trades"],
            name="Active Trades",
            marker={"color": "rgba(29, 78, 216, 0.35)"},
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=portfolio_returns["date"],
            y=portfolio_returns["turnover"],
            mode="lines",
            name="Turnover",
            line={"color": "#0f766e", "width": 2.5},
        ),
        secondary_y=True,
    )
    figure.update_layout(xaxis_title="Date")
    figure.update_yaxes(title_text="Active Trades", secondary_y=False)
    figure.update_yaxes(title_text="Turnover", tickformat=".2f", secondary_y=True)
    return style_figure(figure, height=340)


def prepare_signal_table(latest_signals: pd.DataFrame) -> pd.DataFrame:
    frame = latest_signals.copy().sort_values(["probability_up", "symbol"], ascending=[False, True])
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    frame["probability_up"] = frame["probability_up"].map(lambda value: f"{value:.2%}")
    frame["confidence"] = frame["confidence"].map(lambda value: f"{value:.2%}")
    frame["close"] = frame["close"].map(lambda value: f"{value:,.2f}")
    return frame.rename(
        columns={
            "date": "Date",
            "symbol": "Symbol",
            "close": "Close",
            "probability_up": "Probability Up",
            "signal_label": "Signal",
            "confidence": "Confidence",
        }
    )[["Date", "Symbol", "Close", "Probability Up", "Signal", "Confidence"]]


def prepare_trade_table(trade_book: pd.DataFrame) -> pd.DataFrame:
    frame = trade_book.loc[trade_book["signal"] != 0].copy()
    frame = frame.sort_values(["date", "confidence"], ascending=[False, False]).head(80)
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    frame["probability_up"] = frame["probability_up"].map(lambda value: f"{value:.2%}")
    frame["forward_return"] = frame["forward_return"].map(lambda value: f"{value:.2%}")
    frame["net_return"] = frame["net_return"].map(lambda value: f"{value:.2%}")
    frame["confidence"] = frame["confidence"].map(lambda value: f"{value:.2%}")
    return frame.rename(
        columns={
            "date": "Date",
            "symbol": "Symbol",
            "signal_label": "Signal",
            "probability_up": "Probability Up",
            "forward_return": "Forward Return",
            "net_return": "Net Return",
            "confidence": "Confidence",
        }
    )[["Date", "Symbol", "Signal", "Probability Up", "Forward Return", "Net Return", "Confidence"]]


def health_summary(validation: Dict[str, float], backtest: Dict[str, float]) -> Dict[str, str]:
    accuracy = validation.get("accuracy", 0.0)
    roc_auc = validation.get("roc_auc", 0.0)
    sharpe = backtest.get("sharpe_ratio", 0.0)

    if accuracy >= 0.53 and roc_auc >= 0.51 and sharpe > 0:
        return {
            "label": "Research Read: Promising",
            "tone": "positive",
            "note": "The current configuration is showing directional edge and positive simulated performance.",
        }
    if accuracy >= 0.52 or roc_auc >= 0.51:
        return {
            "label": "Research Read: Improving",
            "tone": "warning",
            "note": "The signal quality is better than the earlier baseline, but the backtest still needs work before this looks investable.",
        }
    return {
        "label": "Research Read: Experimental",
        "tone": "negative",
        "note": "The model is running correctly, but the current evidence is still weak and should be treated as exploratory research only.",
    }


def render_header(data: Dict[str, object]) -> None:
    metrics = data["metrics"]
    validation = metrics["validation"]["overall"]
    backtest = metrics["backtest"]
    config = metrics["config"]
    dataset = metrics["dataset"]
    model = metrics.get("model", {})
    health = health_summary(validation, backtest)

    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-eyebrow">Trading Research Console</div>
            <h1 class="hero-title">Professional visibility into model quality, trade logic, and live-style signals.</h1>
            <p class="hero-copy">
                Run new experiments from the sidebar, compare the strategy against its benchmark, and inspect whether the
                current setup is getting cleaner directional reads or just producing noise.
            </p>
            <div class="hero-meta">
                <span class="health-pill {health["tone"]}">{health["label"]}</span>
                <span class="meta-pill">{len(dataset["symbols"])} symbols</span>
                <span class="meta-pill">{dataset["date_min"][:10]} to {dataset["date_max"][:10]}</span>
                <span class="meta-pill">Threshold {config["probability_threshold"]:.2f}</span>
                <span class="meta-pill">Horizon {config["prediction_horizon"]} day(s)</span>
                <span class="meta-pill">Model: {model.get("family", "Not recorded")}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(health["note"])
    if model.get("notes"):
        st.caption(model["notes"])


def render_metrics(data: Dict[str, object]) -> None:
    metrics = data["metrics"]
    validation = metrics["validation"]["overall"]
    backtest = metrics["backtest"]
    dataset = metrics["dataset"]

    primary = st.columns(4)
    with primary[0]:
        tone = "positive" if validation["accuracy"] >= 0.52 else "negative"
        metric_card("Validation Accuracy", format_percent(validation["accuracy"]), "Walk-forward directional accuracy", tone)
    with primary[1]:
        tone = "positive" if validation.get("roc_auc", 0.0) >= 0.51 else "neutral"
        metric_card("ROC AUC", format_number(validation.get("roc_auc", 0.0), 3), "Probability ranking quality", tone)
    with primary[2]:
        tone = "positive" if backtest["annualized_return"] >= 0 else "negative"
        metric_card("Annualized Return", format_percent(backtest["annualized_return"]), "Simulated portfolio result", tone)
    with primary[3]:
        tone = "positive" if backtest["sharpe_ratio"] > 0 else "negative"
        metric_card("Sharpe Ratio", format_number(backtest["sharpe_ratio"], 2), "Return adjusted for volatility", tone)

    secondary = st.columns(4)
    with secondary[0]:
        tone = "negative" if backtest["max_drawdown"] <= -0.2 else "warning"
        metric_card("Max Drawdown", format_percent(backtest["max_drawdown"]), "Largest peak-to-trough decline", tone)
    with secondary[1]:
        tone = "positive" if backtest["trade_hit_rate"] >= 0.5 else "negative"
        metric_card("Trade Hit Rate", format_percent(backtest["trade_hit_rate"]), "Directional wins on active trades", tone)
    with secondary[2]:
        metric_card("Avg Active Trades", format_number(backtest["avg_active_trades"], 2), "Positions per rebalance date", "neutral")
    with secondary[3]:
        metric_card("Dataset Rows", f"{dataset['rows']:,}", "Training examples after features", "neutral")


def render_status_log(entries: List[Dict[str, str]], placeholder: st.delta_generator.DeltaGenerator | None = None) -> None:
    if not entries:
        if placeholder is not None:
            placeholder.empty()
        return
    rendered = "".join(
        [
            f'<div class="status-entry"><strong>{entry["time"]} · {entry["stage"]}</strong> {entry["message"]}</div>'
            for entry in entries[-8:]
        ]
    )
    if placeholder is None:
        st.markdown(f'<div class="status-board">{rendered}</div>', unsafe_allow_html=True)
    else:
        placeholder.markdown(f'<div class="status-board">{rendered}</div>', unsafe_allow_html=True)


def render_overview_tab(data: Dict[str, object]) -> None:
    left_col, right_col = st.columns([1.45, 1], gap="large")
    with left_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Strategy vs Benchmark</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Cumulative growth of the research strategy alongside the benchmark embedded in the same validation windows.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            build_strategy_comparison_chart(data["portfolio_returns"], data["predictions"]),
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with right_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Monthly Return Map</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Monthly aggregation makes it easier to spot whether performance is persistent or just clustered in short bursts.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_monthly_return_chart(data["portfolio_returns"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    lower_left, lower_right = st.columns([1.15, 1], gap="large")
    with lower_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Rolling Prediction Accuracy</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">A 60-session rolling read helps show whether the classifier is staying above random directionality over time.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_rolling_accuracy_chart(data["predictions"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with lower_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Validation By Fold</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Fold-level stability matters more than one strong quarter. This view shows how the signal behaved through time.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_fold_chart(data["metrics"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_signals_tab(data: Dict[str, object]) -> None:
    latest_signals = data["latest_signals"].copy()

    summary_cols = st.columns(4)
    actionable = latest_signals.loc[latest_signals["signal_label"] != "FLAT"]
    highest_probability = float(latest_signals["probability_up"].max())
    highest_confidence = float(latest_signals["confidence"].max())
    with summary_cols[0]:
        metric_card("Actionable Signals", str(int(len(actionable))), "Symbols clearing the trade threshold", "neutral")
    with summary_cols[1]:
        metric_card("Long Ideas", str(int((latest_signals["signal_label"] == "LONG").sum())), "Current bullish signals", "positive")
    with summary_cols[2]:
        metric_card("Short Ideas", str(int((latest_signals["signal_label"] == "SHORT").sum())), "Current bearish signals", "warning")
    with summary_cols[3]:
        metric_card("Top Conviction", format_percent(highest_confidence), "Distance from the model midpoint", "neutral")

    chart_col, filter_col = st.columns([1.15, 0.9], gap="large")
    with chart_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Latest Signal Ladder</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Probability scores for the most recent snapshot. Bars are colored by trade direction after the configured threshold is applied.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_signal_chart(latest_signals), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with filter_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Signal Filters</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Use these controls to focus on the names you would actually review for a research note or trade candidate list.</p>',
            unsafe_allow_html=True,
        )
        signal_filter = st.selectbox("Signal direction", ["All", "LONG", "FLAT", "SHORT"])
        min_probability = st.slider("Minimum probability", 0.0, 1.0, float(max(0.50, highest_probability - 0.15)), 0.01)
        min_confidence = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.01)
        filtered = latest_signals.copy()
        if signal_filter != "All":
            filtered = filtered.loc[filtered["signal_label"] == signal_filter]
        filtered = filtered.loc[
            (filtered["probability_up"] >= min_probability) & (filtered["confidence"] >= min_confidence)
        ]
        st.caption(f"{len(filtered)} of {len(latest_signals)} symbols match the current filter.")
        preview = filtered.sort_values("probability_up", ascending=False).head(6)
        if preview.empty:
            st.info("No symbols match the current filter.")
        else:
            st.dataframe(
                preview[["symbol", "signal_label", "probability_up", "confidence"]].rename(
                    columns={
                        "symbol": "Symbol",
                        "signal_label": "Signal",
                        "probability_up": "Probability Up",
                        "confidence": "Confidence",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-title">Latest Signals Table</h3>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">This is the full latest snapshot sorted by the strongest upward probability.</p>',
        unsafe_allow_html=True,
    )
    st.dataframe(prepare_signal_table(latest_signals), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_trades_tab(data: Dict[str, object]) -> None:
    left_col, right_col = st.columns([1.1, 1], gap="large")
    with left_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Recent Active Trades</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Only trades that actually cleared the threshold are shown here, sorted by recency and conviction.</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(prepare_trade_table(data["trade_book"]), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Trade Return Distribution</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">A healthy strategy usually shows a rightward drift here, not just a few isolated winners.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_trade_distribution_chart(data["trade_book"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-title">Portfolio Activity</h3>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Active trade count and turnover help explain whether the strategy is sparse and selective or constantly churning.</p>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_activity_chart(data["portfolio_returns"]), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_diagnostics_tab(data: Dict[str, object]) -> None:
    metrics = data["metrics"]
    diagnostics_left, diagnostics_right = st.columns([1.1, 1], gap="large")
    with diagnostics_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Fold Metrics</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Decision thresholds are calibrated per fold using the most recent slice of the training window.</p>',
            unsafe_allow_html=True,
        )
        fold_table = pd.DataFrame(metrics["validation"]["folds"]).rename(
            columns={
                "fold": "Fold",
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
                "roc_auc": "ROC AUC",
                "decision_threshold": "Decision Threshold",
                "train_rows": "Train Rows",
                "test_rows": "Test Rows",
            }
        )
        st.dataframe(fold_table, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with diagnostics_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">Run Details</h3>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Configuration, dataset coverage, and model metadata for this loaded artifact set.</p>',
            unsafe_allow_html=True,
        )
        details = {
            "Artifact Directory": str(data["artifact_dir"]),
            "Last Updated": data["last_updated"].strftime("%Y-%m-%d %H:%M:%S"),
            "Model Family": metrics.get("model", {}).get("family", "Not recorded"),
            "Model Notes": metrics.get("model", {}).get("notes", ""),
        }
        details.update(metrics["config"])
        st.json(details, expanded=False)
        st.markdown("</div>", unsafe_allow_html=True)


def render_artifacts_tab(data: Dict[str, object]) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-title">Saved Artifacts</h3>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Download the outputs behind the dashboard if you want to inspect them in notebooks or external reporting tools.</p>',
        unsafe_allow_html=True,
    )
    for file_path in sorted(data["artifact_dir"].iterdir()):
        if not file_path.is_file():
            continue
        modified = datetime.fromtimestamp(file_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        st.markdown(
            f"""
            <div class="artifact-row">
                <div class="artifact-name">{file_path.name}</div>
                <p class="artifact-meta">{format_bytes(file_path.stat().st_size)} · Updated {modified}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with file_path.open("rb") as handle:
            st.download_button(
                label=f"Download {file_path.name}",
                data=handle.read(),
                file_name=file_path.name,
                use_container_width=True,
                key=f"download-{file_path.name}",
            )
    st.markdown("</div>", unsafe_allow_html=True)


def render_dashboard(data: Dict[str, object]) -> None:
    render_header(data)
    render_metrics(data)
    tabs = st.tabs(["Overview", "Signals", "Trades", "Diagnostics", "Artifacts"])
    with tabs[0]:
        render_overview_tab(data)
    with tabs[1]:
        render_signals_tab(data)
    with tabs[2]:
        render_trades_tab(data)
    with tabs[3]:
        render_diagnostics_tab(data)
    with tabs[4]:
        render_artifacts_tab(data)


def render_empty_state(selected_artifact_dir: str) -> None:
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-eyebrow">Ready To Run</div>
            <h1 class="hero-title">Launch a research run or load saved artifacts.</h1>
            <p class="hero-copy">
                The dashboard will populate with validation metrics, strategy-vs-benchmark curves, signal ladders, and trade diagnostics
                as soon as you run the pipeline from the sidebar. It will also load an existing artifact folder if one is already available.
            </p>
            <div class="hero-meta">
                <span class="meta-pill">Suggested artifact folder: {selected_artifact_dir}</span>
                <span class="meta-pill">Daily data pipeline</span>
                <span class="meta-pill">Walk-forward evaluation</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_dashboard() -> None:
    configure_page()

    st.session_state.setdefault("selected_artifact_dir", find_default_artifact_dir())
    st.session_state.setdefault("status_log", [])
    st.session_state.setdefault("active_data", None)

    with st.sidebar:
        st.title("Research Controls")
        st.caption("Run a new experiment or load an existing artifact folder.")
        with st.form("run_form"):
            st.markdown("### Universe")
            symbols_text = st.text_area("Symbols", value=", ".join(DEFAULT_SYMBOLS), height=110)
            start_date_value = st.date_input("Start date", value=date(2016, 1, 1))
            end_date_enabled = st.toggle("Use end date", value=False)
            end_date_value = st.date_input("End date", value=date.today(), disabled=not end_date_enabled)
            artifact_dir_input = st.text_input("Artifact directory", value=st.session_state["selected_artifact_dir"])

            st.markdown("### Market Context")
            benchmark = st.text_input("Benchmark", value="SPY")
            volatility_symbol = st.text_input("Volatility symbol", value="^VIX")

            with st.expander("Advanced settings", expanded=False):
                horizon = st.number_input("Prediction horizon (days)", min_value=1, max_value=30, value=1, step=1)
                threshold = st.slider("Trade threshold", min_value=0.50, max_value=0.80, value=0.55, step=0.01)
                transaction_cost_bps = st.number_input(
                    "Transaction cost (bps)",
                    min_value=0.0,
                    max_value=100.0,
                    value=5.0,
                )
                train_years = st.number_input("Training window (years)", min_value=1, max_value=10, value=4, step=1)
                test_months = st.number_input("Test window (months)", min_value=1, max_value=12, value=3, step=1)
                min_history_days = st.number_input(
                    "Minimum history days",
                    min_value=21,
                    max_value=252,
                    value=126,
                    step=21,
                )

            action_left, action_right = st.columns(2)
            with action_left:
                submitted = st.form_submit_button("Run Pipeline", use_container_width=True)
            with action_right:
                load_existing = st.form_submit_button("Load Artifacts", use_container_width=True)

        st.caption("Tip: `artifacts/dashboard` is used for fresh UI runs, while `artifacts/smoke` loads the earlier sample output.")

    status_placeholder = st.empty()
    progress_placeholder = st.empty()

    if submitted:
        artifact_dir = Path(artifact_dir_input)
        st.session_state["selected_artifact_dir"] = str(artifact_dir)
        st.session_state["status_log"] = []
        progress_bar = progress_placeholder.progress(0, text="Queued")

        def on_progress(stage: str, message: str, progress: float) -> None:
            st.session_state["status_log"] = [
                *st.session_state["status_log"],
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "stage": STAGE_LABELS.get(stage, stage.title()),
                    "message": message,
                },
            ]
            progress_bar.progress(min(max(int(progress * 100), 0), 100), text=message)
            render_status_log(st.session_state["status_log"], status_placeholder)

        try:
            result = run_pipeline(
                PipelineConfig(
                    symbols=parse_symbols(symbols_text),
                    start_date=start_date_value.isoformat(),
                    end_date=end_date_value.isoformat() if end_date_enabled else None,
                    benchmark_symbol=benchmark.strip().upper(),
                    volatility_symbol=volatility_symbol.strip().upper(),
                    prediction_horizon=int(horizon),
                    probability_threshold=float(threshold),
                    transaction_cost_bps=float(transaction_cost_bps),
                    train_years=int(train_years),
                    test_months=int(test_months),
                    min_history_days=int(min_history_days),
                    artifact_dir=artifact_dir,
                ),
                progress_callback=on_progress,
            )
            st.session_state["active_data"] = load_dashboard_data(Path(result["artifact_dir"]))
            st.success(f"Run complete. Artifacts saved to {result['artifact_dir']}.")
        except Exception as exc:
            progress_placeholder.empty()
            st.error("The research run failed. The traceback is shown below so we can debug it quickly.")
            st.exception(exc)

    if load_existing and not submitted:
        artifact_dir = Path(artifact_dir_input)
        st.session_state["selected_artifact_dir"] = str(artifact_dir)
        data = load_dashboard_data(artifact_dir)
        if data is None:
            st.warning(f"No dashboard-ready artifacts found in {artifact_dir}.")
        else:
            st.session_state["active_data"] = data
            st.success(f"Loaded artifacts from {artifact_dir.resolve()}.")

    if st.session_state["active_data"] is None:
        default_data = load_dashboard_data(Path(st.session_state["selected_artifact_dir"]))
        if default_data is not None:
            st.session_state["active_data"] = default_data

    render_status_log(st.session_state["status_log"], status_placeholder)

    if st.session_state["active_data"] is not None:
        render_dashboard(st.session_state["active_data"])
    else:
        render_empty_state(st.session_state["selected_artifact_dir"])


if __name__ == "__main__":
    run_dashboard()
