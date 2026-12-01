"""The bot's own machine-learning forecast for every stock on the watchlist.

One model learns from every stock on the watchlist at once (pooled), which gives it tens of
thousands of examples instead of a couple of thousand:

1. Features (all known on the day, no look-ahead): the stock's momentum over a week, a month and
   three months, where it sits against its 50- and 200-day averages, RSI, MACD, volatility and
   distance from its 1-year high, plus market context (the S&P 500 ETF's month and trend) and how
   the stock has done against the market.
2. Model: strongly regularized logistic regression, fitted with Newton's method, predicting whether
   the price is higher a week and a month from now.
3. Honest test: walk-forward. The model is retrained every month on data known at that point only and
   graded on the next month it has never seen. Its hit rate is compared with guessing "up" every time,
   and its odds with each stock's own historical up-rate (Brier skill).
4. Self-correction: the final odds are pulled toward what actually happened when the model gave
   similar odds out of sample (calibration). Real logged calls are graded later (live_record).

Nothing here is certain. Short-horizon stock moves are close to random; a model that beats the
"always up" guess by a few points is doing well.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from stockbot import predict

OWN = list(predict.FEATURES)
MARKET = ["mkt_ret_20", "mkt_vs_sma200", "rel_60"]
LABELS = {
    "ret_5": "past week", "ret_20": "past month", "ret_60": "past 3 months",
    "px_vs_sma50": "vs 50-day average", "px_vs_sma200": "vs 200-day average",
    "sma50_vs_sma200": "long trend (50 vs 200-day)", "rsi_14": "RSI", "macd_hist": "momentum (MACD)",
    "vol_20": "volatility", "drawdown_252": "distance from 1-year high",
    "mkt_ret_20": "market's past month", "mkt_vs_sma200": "market trend", "rel_60": "vs the market (3 mo)",
}


def _f(x, n=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


class Logit:
    """Logistic regression with an L2 penalty, solved by Newton's method (fast and exact)."""

    def __init__(self, l2: float = 1.0, iters: int = 25):
        self.l2, self.iters = l2, iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logit":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        k = Z.shape[1]
        reg = np.full(k, self.l2)
        reg[-1] = 0.0  # no penalty on the intercept
        w = np.zeros(k)
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(k)
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w, self.b = w[:-1], w[-1]
        return self

    def z(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd

    def proba(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self.z(X) @ self.w + self.b, -30, 30)))


def features(df: pd.DataFrame, market: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    feat = predict.add_indicators(df)
    cols = list(OWN)
    if market is not None and len(market) > 250:
        m = market["Close"].reindex(feat.index.union(market.index)).ffill().reindex(feat.index)
        msma = market["Close"].rolling(200).mean().reindex(feat.index.union(market.index)).ffill().reindex(feat.index)
        # market returns measured over calendar-aligned rows of the stock's own index
        feat["mkt_ret_20"] = m.pct_change(20, fill_method=None)
        feat["mkt_vs_sma200"] = m / msma - 1
        feat["rel_60"] = feat["Close"].pct_change(60) - m.pct_change(60, fill_method=None)
        cols += MARKET
    return feat, cols


def _bucket_calibrate(p: float, ps: np.ndarray, ys: np.ndarray, k: int = 300) -> float:
    """Pull p toward the hit rate of past out-of-sample calls with similar odds."""
    for lo, hi in ((0, .45), (.45, .55), (.55, .6), (.6, .65), (.65, .7), (.7, 1.01)):
        if lo <= p < hi:
            m = (ps >= lo) & (ps < hi)
            n = int(m.sum())
            if n == 0:
                return p
            w = n / (n + k)
            return w * float(ys[m].mean()) + (1 - w) * p
    return p


def _dataset(histories: dict, market: pd.DataFrame | None, ppy: dict, months: float) -> tuple[pd.DataFrame, list[str]]:
    """One table for every stock: features per day, the outcome, and the day that outcome became known."""
    parts, cols = [], list(OWN)
    for t, df in histories.items():
        if len(df) < 300:
            continue
        feat, cols = features(df, market)
        h = max(5, round(ppy.get(t, 252) * months / 12))
        fwd = feat["Close"].shift(-h) / feat["Close"] - 1
        feat["y"] = (fwd > 0).astype(float).where(fwd.notna())
        feat["known"] = pd.Series(feat.index, index=feat.index).shift(-h)
        feat["t"], feat["h"] = t, h
        parts.append(feat.dropna(subset=cols)[cols + ["y", "known", "t", "h"]])
    return (pd.concat(parts) if parts else pd.DataFrame()), cols


L2 = 20000.0  # strong shrinkage: in walk-forward tests, lighter settings overfit and lost to the base rate


def pooled(histories: dict, market: pd.DataFrame | None, ppy: dict, months: float) -> dict:
    """Train one model on all stocks together, test it walk-forward month by month, forecast today."""
    D, cols = _dataset(histories, market, ppy, months)
    if D.empty:
        return {}
    cuts = pd.date_range(D.index.min() + pd.DateOffset(years=2), D.index.max(), freq="MS")
    tests = []
    for d0, d1 in zip(cuts[:-1], cuts[1:]):
        tr = D[(D["known"] <= d0) & D["y"].notna()]
        te = D[(D.index > d0) & (D.index <= d1) & D["y"].notna()]
        if len(tr) < 1000 or te.empty:
            continue
        m = Logit(L2).fit(tr[cols].to_numpy(float), tr["y"].to_numpy())
        base = tr.groupby("t")["y"].mean()
        tests.append(te.assign(p=m.proba(te[cols].to_numpy(float)), b=te["t"].map(base).fillna(tr["y"].mean()))[["t", "y", "p", "b"]])
    R = pd.concat(tests) if tests else pd.DataFrame(columns=["t", "y", "p", "b"])

    known = D[D["y"].notna()]
    mdl = Logit(L2).fit(known[cols].to_numpy(float), known["y"].to_numpy())
    base_now = known.groupby("t")["y"].mean()
    ps, ys = R["p"].to_numpy(float), R["y"].to_numpy(float)

    def score(r):
        if len(r) < 60:
            return {}
        bs, bb = ((r.p - r.y) ** 2).mean(), ((r.b - r.y) ** 2).mean()
        up = r.y.mean()
        return {"acc": _f(((r.p >= .5) == (r.y == 1)).mean()), "always_up": _f(max(up, 1 - up)),
                "skill": _f(1 - bs / bb if bb > 0 else 0), "n_test": int(len(r))}

    overall = score(R)
    if len(R):
        overall["years_tested"] = _f((R.index.max() - R.index.min()).days / 365.25, 1)
    out = {}
    for t in D["t"].unique():
        last = D[D["t"] == t].iloc[-1:]
        x = last[cols].to_numpy(float)
        p_raw = float(mdl.proba(x)[0])
        p = _bucket_calibrate(p_raw, ps, ys) if len(ps) else p_raw
        contrib = mdl.z(x)[0] * mdl.w
        order = np.argsort(-np.abs(contrib))[:4]
        drivers = [{"f": cols[i], "label": LABELS.get(cols[i], cols[i]), "push": _f(contrib[i], 3),
                    "value": _f(x[0, i], 4)} for i in order if abs(contrib[i]) > 0.005]
        out[t] = {"p": _f(p), "p_raw": _f(p_raw), "base": _f(base_now.get(t)), "horizon": int(last["h"].iloc[0]),
                  "as_of": last.index[-1].strftime("%Y-%m-%d"), "drivers": drivers, **score(R[R["t"] == t])}
    return {"stocks": out, "overall": overall, "features": len(cols), "rows": int(len(known))}


def verdict(m: dict | None, overall: dict) -> str:
    if not m or m.get("p") is None:
        return "no read"
    if (overall.get("skill") or 0) < 0.02:
        return "no clear edge"
    return "leans up" if m["p"] >= .6 else "leans down" if m["p"] <= .45 else "mixed"


def build(histories: dict, market: pd.DataFrame | None, ppy: dict) -> tuple[dict, dict]:
    """ML forecast for every stock, a week and a month ahead, plus the model's overall test record."""
    month = pooled(histories, market, ppy, 1)
    week = pooled(histories, market, ppy, 12 / 52)
    per = {}
    for t, m in month.get("stocks", {}).items():
        per[t] = {"month": m, "week": week.get("stocks", {}).get(t), "verdict": verdict(m, month.get("overall", {}))}
    summary = {"month": month.get("overall"), "week": week.get("overall"), "features": month.get("features"),
               "rows": month.get("rows"), "stocks": len(per)}
    return per, summary


def live_record(runs: list, histories: dict, ppy: dict) -> dict:
    """Grade the bot's real, logged month-ahead calls once a month has passed."""
    rows = []
    for r in runs:
        calls = r.get("ml") or {}
        for t, p in calls.items():
            df = histories.get(t)
            if df is None or p is None:
                continue
            c = df["Close"]
            pos = c.index.searchsorted(pd.Timestamp(r["date"]), side="right") - 1
            h = round(ppy.get(t, 252) / 12)
            if pos < 0 or pos + h >= len(c):
                continue
            rows.append((float(p), float(c.iloc[pos + h] > c.iloc[pos])))
    if not rows:
        return {"n": 0}
    p = np.array([x[0] for x in rows])
    y = np.array([x[1] for x in rows])
    return {"n": len(rows), "hit": _f(((p >= .5) == (y == 1)).mean()), "always_up": _f(max(y.mean(), 1 - y.mean()))}
