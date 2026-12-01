"""Trend prediction for an ETF such as VOO.

Two complementary views:

1. Technical trend read  - moving averages, RSI, MACD, momentum, combined into a score.
2. Statistical model     - an L2-regularized logistic regression (pure numpy) trained on
                           those indicators to estimate P(price is higher in N trading days).
                           It is validated walk-forward on data it never trained on and
                           compared to the naive "always predict up" baseline, so you can
                           see whether it has any edge at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FEATURES = [
    "ret_5", "ret_20", "ret_60",
    "px_vs_sma50", "px_vs_sma200", "sma50_vs_sma200",
    "rsi_14", "macd_hist", "vol_20", "drawdown_252",
]


# --------------------------------------------------------------------------- indicators
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    out["sma20"] = c.rolling(20).mean()
    out["sma50"] = c.rolling(50).mean()
    out["sma200"] = c.rolling(200).mean()
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["rsi"] = rsi(c)

    out["ret_5"] = c.pct_change(5)
    out["ret_20"] = c.pct_change(20)
    out["ret_60"] = c.pct_change(60)
    out["px_vs_sma50"] = c / out["sma50"] - 1
    out["px_vs_sma200"] = c / out["sma200"] - 1
    out["sma50_vs_sma200"] = out["sma50"] / out["sma200"] - 1
    out["rsi_14"] = (out["rsi"] - 50) / 50
    out["macd_hist"] = (out["macd"] - out["macd_signal"]) / c
    out["vol_20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    out["drawdown_252"] = c / c.rolling(252, min_periods=20).max() - 1
    return out


# --------------------------------------------------------------------------- model
class LogisticModel:
    def __init__(self, l2: float = 1.0, lr: float = 0.1, epochs: int = 2000):
        self.l2, self.lr, self.epochs = l2, lr, epochs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticModel":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        n, k = Z.shape
        self.w, self.b = np.zeros(k), 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(Z @ self.w + self.b)
            g = p - y
            self.w -= self.lr * (Z.T @ g / n + self.l2 * self.w / n)
            self.b -= self.lr * g.mean()
        return self

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(((X - self.mu) / self.sd) @ self.w + self.b)


@dataclass
class Backtest:
    n_predictions: int
    accuracy: float
    baseline_accuracy: float  # always predicting "up"
    up_precision: float       # when model said up, how often was it right


@dataclass
class Prediction:
    ticker: str
    as_of: str
    close: float
    horizon: int
    prob_up: float
    trend: str                # Uptrend / Downtrend / Sideways
    trend_score: int          # -5 .. +5
    signal: str               # BULLISH / BEARISH / NEUTRAL
    indicators: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    backtest: Backtest | None = None


def _labelled(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    d = df.copy()
    d["fwd_ret"] = d["Close"].shift(-horizon) / d["Close"] - 1
    d["target"] = (d["fwd_ret"] > 0).astype(float)
    d.loc[d["fwd_ret"].isna(), "target"] = np.nan
    return d


def walk_forward(feat: pd.DataFrame, horizon: int, min_train: int = 500, step: int = 21) -> Backtest | None:
    """Retrain every `step` days on all *completed* past samples, predict the next block."""
    d = feat.dropna(subset=FEATURES)
    X, y = d[FEATURES].to_numpy(), d["target"].to_numpy()
    preds, actual = [], []
    for start in range(min_train, len(d), step):
        train_end = start - horizon  # labels for the last `horizon` rows aren't known yet at `start`
        mask = ~np.isnan(y[:train_end])
        if mask.sum() < 100:
            continue
        model = LogisticModel().fit(X[:train_end][mask], y[:train_end][mask])
        block = slice(start, min(start + step, len(d)))
        yb = y[block]
        ok = ~np.isnan(yb)
        preds.extend(model.predict_proba(X[block][ok]))
        actual.extend(yb[ok])
    if len(preds) < 50:
        return None
    p, a = np.array(preds) > 0.5, np.array(actual).astype(bool)
    return Backtest(
        n_predictions=len(p),
        accuracy=float((p == a).mean()),
        baseline_accuracy=float(a.mean()),
        up_precision=float(a[p].mean()) if p.any() else float("nan"),
    )


def technical_read(row: pd.Series) -> tuple[int, list[str]]:
    score, reasons = 0, []

    def vote(cond_up, cond_down, up_msg, down_msg):
        nonlocal score
        if cond_up:
            score += 1
            reasons.append("+ " + up_msg)
        elif cond_down:
            score -= 1
            reasons.append("- " + down_msg)

    c = row["Close"]
    vote(c > row["sma200"], c < row["sma200"], "price above 200-day SMA (long-term uptrend)",
         "price below 200-day SMA (long-term downtrend)")
    vote(row["sma50"] > row["sma200"], row["sma50"] < row["sma200"], "50-day SMA above 200-day (golden-cross regime)",
         "50-day SMA below 200-day (death-cross regime)")
    vote(c > row["sma20"], c < row["sma20"], "price above 20-day SMA (short-term strength)",
         "price below 20-day SMA (short-term weakness)")
    vote(row["macd"] > row["macd_signal"], row["macd"] < row["macd_signal"], "MACD above signal line (momentum rising)",
         "MACD below signal line (momentum fading)")
    vote(row["ret_60"] > 0.02, row["ret_60"] < -0.02, f"3-month return {row['ret_60']:+.1%}",
         f"3-month return {row['ret_60']:+.1%}")
    if row["rsi"] >= 70:
        reasons.append(f"! RSI {row['rsi']:.0f}: overbought, pullback risk")
    elif row["rsi"] <= 30:
        reasons.append(f"! RSI {row['rsi']:.0f}: oversold, bounce potential")
    return score, reasons


def predict(df: pd.DataFrame, ticker: str = "VOO", horizon: int = 20, backtest: bool = True) -> Prediction:
    if len(df) < 300:
        raise ValueError(f"need at least 300 days of history, got {len(df)}")
    feat = _labelled(add_indicators(df), horizon)
    last = feat.iloc[-1]

    train = feat.dropna(subset=FEATURES + ["target"])
    model = LogisticModel().fit(train[FEATURES].to_numpy(), train["target"].to_numpy())
    prob_up = float(model.predict_proba(last[FEATURES].to_numpy(dtype=float)[None, :])[0])

    score, reasons = technical_read(last)
    trend = "Uptrend" if score >= 2 else "Downtrend" if score <= -2 else "Sideways"

    # Signal blends the model and the technical read; both must lean the same way.
    if prob_up >= 0.55 and score >= 1:
        signal = "BULLISH"
    elif prob_up <= 0.45 and score <= -1:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    return Prediction(
        ticker=ticker.upper(),
        as_of=str(feat.index[-1].date()),
        close=float(last["Close"]),
        horizon=horizon,
        prob_up=prob_up,
        trend=trend,
        trend_score=score,
        signal=signal,
        indicators={
            "SMA 20": last["sma20"], "SMA 50": last["sma50"], "SMA 200": last["sma200"],
            "RSI 14": last["rsi"], "MACD": last["macd"], "MACD signal": last["macd_signal"],
            "20d volatility (ann.)": last["vol_20"], "From 52w high": last["drawdown_252"],
        },
        reasons=reasons,
        backtest=walk_forward(feat, horizon) if backtest else None,
    )


def format_prediction(p: Prediction) -> str:
    lines = [
        f"=== {p.ticker} trend prediction (as of {p.as_of}) ===",
        f"Last close:        ${p.close:,.2f}",
        f"Trend:             {p.trend} (technical score {p.trend_score:+d} of ±5)",
        f"P(up in {p.horizon} days):  {p.prob_up:.1%}",
        f"Signal:            {p.signal}",
        "",
        "Indicators:",
    ]
    for k, v in p.indicators.items():
        if k in ("20d volatility (ann.)", "From 52w high"):
            lines.append(f"  {k:<22} {v:+.1%}" if k == "From 52w high" else f"  {k:<22} {v:.1%}")
        elif k.startswith("SMA"):
            lines.append(f"  {k:<22} ${v:,.2f}")
        else:
            lines.append(f"  {k:<22} {v:,.2f}")
    lines += ["", "Why:"] + [f"  {r}" for r in p.reasons]
    if p.backtest:
        b = p.backtest
        edge = b.accuracy - b.baseline_accuracy
        lines += [
            "",
            f"Walk-forward backtest ({b.n_predictions} out-of-sample predictions):",
            f"  Model accuracy:             {b.accuracy:.1%}",
            f"  'Always up' baseline:       {b.baseline_accuracy:.1%}",
            f"  Edge over baseline:         {edge:+.1%}",
            f"  Precision of 'up' calls:    {b.up_precision:.1%}",
        ]
        if edge <= 0.01:
            lines.append("  Note: the model has no meaningful edge over simply assuming the market rises.")
    lines += ["", "Not financial advice. Short-term index moves are close to random; use this as one input."]
    return "\n".join(lines)
