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


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _calibrate(p: np.ndarray, b: np.ndarray, ps: np.ndarray, bs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Re-map odds so that, on earlier calls, what it said matched what happened (Platt scaling on the
    blend and the stock's own up-rate), so stocks keep their differences when those proved real."""
    p = np.asarray(p, float)
    if len(ps) < 500 or len(np.unique(ys)) < 2:
        return p
    m = _cal_model(ps, bs, ys)
    return m.proba(np.column_stack([_logit(p), _logit(b)]))


def _cal_model(ps: np.ndarray, bs: np.ndarray, ys: np.ndarray) -> "Logit":
    return Logit(l2=1.0).fit(np.column_stack([_logit(ps), _logit(bs)]), ys)


BUCKETS = ((0, .4), (.4, .5), (.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, .8), (.8, 1.01))
L2 = 20000.0     # strong shrinkage: in walk-forward tests, lighter settings overfit and lost to the base rate
SHARP = 150.0    # how hard the blend leans toward the method with the lower recent error
HALF_LIFE = 3.0  # years: recent results count more when weighing the methods
METHODS = ("base", "ml", "pattern")
NAMES = {"base": "history", "ml": "signals", "pattern": "pattern"}


def _dataset(histories: dict, market: pd.DataFrame | None, ppy: dict, months: float) -> tuple[pd.DataFrame, list[str]]:
    """One table for every stock: features, pattern, the outcome, and the day that outcome became known."""
    from stockbot.analysis import pattern_series

    parts, cols = [], list(OWN)
    for t, df in histories.items():
        if len(df) < 300:
            continue
        feat, cols = features(df, market)
        h = max(5, round(ppy.get(t, 252) * months / 12))
        fwd = feat["Close"].shift(-h) / feat["Close"] - 1
        feat["y"] = (fwd > 0).astype(float).where(fwd.notna())
        feat["fwd"] = fwd
        feat["known"] = pd.Series(feat.index, index=feat.index).shift(-h)
        feat["pat"] = pattern_series(df).reindex(feat.index)
        feat["t"], feat["h"] = t, h
        parts.append(feat.dropna(subset=cols + ["pat"])[cols + ["y", "fwd", "known", "pat", "t", "h"]])
    return (pd.concat(parts).sort_index() if parts else pd.DataFrame()), cols


def _members(tr: pd.DataFrame, te: pd.DataFrame, cols: list[str], h: int) -> tuple[dict, Logit]:
    """Each method's odds for the rows in `te`, using only the training rows `tr`."""
    base = tr.groupby("t")["y"].mean()
    b = te["t"].map(base).fillna(tr["y"].mean()).to_numpy(float)
    mdl = Logit(L2).fit(tr[cols].to_numpy(float), tr["y"].to_numpy())
    g = tr.groupby(["t", "pat"])["y"].agg(["mean", "count"])
    key = pd.MultiIndex.from_arrays([te["t"], te["pat"]])
    pm, pn = g["mean"].reindex(key).to_numpy(float), g["count"].reindex(key).fillna(0).to_numpy(float)
    k = 20 * h  # daily rows overlap, so a setup's real sample size is far smaller than its row count
    pat = np.where(pn > 0, (np.nan_to_num(pm) * pn + b * k) / (pn + k), b)
    return {"base": b, "ml": mdl.proba(te[cols].to_numpy(float)), "pattern": pat}, mdl


def _weights(R: pd.DataFrame, asof: pd.Timestamp) -> dict:
    """Trust each method by its recent error on outcomes already known at `asof`."""
    k = R[R["known"] <= asof]
    if len(k) < 500:
        return {"base": 1.0, "ml": 0.0, "pattern": 0.0}
    age = (asof - k.index).days.to_numpy() / 365.25
    w = 0.5 ** (age / HALF_LIFE)
    err = {m: float(np.average((k[m] - k["y"]) ** 2, weights=w)) for m in METHODS}
    lo = min(err.values())
    raw = {m: math.exp(-SHARP * (e - lo)) for m, e in err.items()}
    s = sum(raw.values())
    return {m: v / s for m, v in raw.items()}


def _score(r: pd.DataFrame) -> dict:
    if len(r) < 60:
        return {}
    up = float(r["y"].mean())
    bs, bb = float(((r["p"] - r["y"]) ** 2).mean()), float(((r["base"] - r["y"]) ** 2).mean())
    return {"acc": _f(((r["p"] >= .5) == (r["y"] == 1)).mean()), "always_up": _f(max(up, 1 - up)),
            "skill": _f(1 - bs / bb if bb > 0 else 0), "n": int(len(r))}


def horizon_model(histories: dict, market: pd.DataFrame | None, ppy: dict, months: float) -> dict:
    """Walk forward month by month: every method predicts the next month from the past only, the blend
    weights shift toward whichever method has recently been right, and the blend is calibrated on its own
    earlier calls. Then forecast today with everything known."""
    D, cols = _dataset(histories, market, ppy, months)
    if D.empty:
        return {}
    cuts = pd.date_range(D.index.min() + pd.DateOffset(years=2), D.index.max(), freq="MS")
    tests = []
    R = pd.DataFrame(columns=["y", "known", *METHODS])
    for d0, d1 in zip(cuts[:-1], cuts[1:]):
        tr = D[(D["known"] <= d0) & D["y"].notna()]
        te = D[(D.index > d0) & (D.index <= d1) & D["y"].notna()]
        if len(tr) < 1000 or tr["t"].nunique() < 2 or te.empty:
            continue
        mem, _ = _members(tr, te, cols, int(te["h"].median()))
        w = _weights(R, d0) if len(R) else {"base": 1.0, "ml": 0.0, "pattern": 0.0}
        blend = sum(w[m] * mem[m] for m in METHODS)
        done = R[R["known"] <= d0] if len(R) else R
        p = _calibrate(blend, mem["base"], done["blend"].to_numpy(float), done["base"].to_numpy(float), done["y"].to_numpy(float)) if len(done) else blend
        chunk = te[["t", "y", "fwd", "known"]].assign(**mem, blend=blend, p=p)
        tests.append(chunk)
        R = pd.concat([R, chunk]) if len(R) else chunk
    if not tests:
        return {}
    R = pd.concat(tests)

    # Today's forecast: train on everything known now, weigh methods by everything graded so far.
    now = D.index.max()
    known = D[D["y"].notna()]
    last = D.groupby("t").tail(1)
    h_med = int(last["h"].median())
    mem, mdl = _members(known, last, cols, h_med)
    w = _weights(R, now)
    cal = _cal_model(R["blend"].to_numpy(float), R["base"].to_numpy(float), R["y"].to_numpy(float)) if len(R) >= 500 else None
    model = export_model(cols, mdl, w, cal, known, h_med)
    # today's odds come from the exported model itself, so the app's live recalculation matches exactly
    p_now = np.array([apply_model(model, t, last[cols].to_numpy(float)[i], last["pat"].iloc[i]) for i, t in enumerate(last["t"].to_numpy())])

    # Learning curve: how the blend did each year versus just guessing "up".
    curve = []
    for yr, g in R.groupby(R.index.year):
        s = _score(g)
        if s:
            curve.append({"y": int(yr), "acc": s["acc"], "up": s["always_up"], "skill": s["skill"]})
    calib = []
    for lo, hi in BUCKETS:
        m = (R["p"] >= lo) & (R["p"] < hi)
        if m.sum() >= 200:
            calib.append({"said": _f(R["p"][m].mean(), 3), "real": _f(R["y"][m].mean(), 3), "n": int(m.sum())})

    out = {}
    for i, t in enumerate(last["t"].to_numpy()):
        mine = R[R["t"] == t]
        if len(mine) < 120:  # not enough graded history for this stock at this horizon
            continue
        x = last[cols].to_numpy(float)[i:i + 1]
        contrib = mdl.z(x)[0] * mdl.w
        order = np.argsort(-np.abs(contrib))[:3]
        sim = mine[(mine["p"] - p_now[i]).abs() < .05]["fwd"]
        out[t] = {"p": _f(p_now[i]), "h": int(last["h"].iloc[i]),
                  "drivers": [{"label": LABELS.get(cols[j], cols[j]), "push": _f(contrib[j], 3)} for j in order if abs(contrib[j]) > .005],
                  "typical": _f(sim.median()) if len(sim) >= 60 else None, **_score(mine)}
    return {"stocks": out, "model": model, "overall": _score(R), "weights": {NAMES[m]: _f(v, 3) for m, v in w.items()},
            "curve": curve, "calib": calib, "rows": int(len(known)), "years": _f((R.index.max() - R.index.min()).days / 365.25, 1)}


HORIZONS = {"week": 12 / 52, "month": 1.0, "year": 12.0}
PATTERNS = ("near_high", "strong_up", "pullback", "bounce", "downtrend", "sideways")


def _lin(m: "Logit") -> dict:
    return {"mu": [float(v) for v in m.mu], "sd": [float(v) for v in m.sd], "w": [float(v) for v in m.w], "b": float(m.b)}


def export_model(cols: list, mdl: "Logit", w: dict, cal, known: pd.DataFrame, h: int) -> dict:
    """Everything needed to recompute today's odds from fresh features: the signals model, how much each
    method is trusted, the calibration map, and each stock's base rate and pattern odds."""
    base = known.groupby("t")["y"].mean()
    g = known.groupby(["t", "pat"])["y"].agg(["mean", "count"])
    k = 20 * h
    stocks = {}
    for t, b in base.items():
        pat = {}
        for name in PATTERNS:
            if (t, name) in g.index:
                pm, pn = g.loc[(t, name)]
                pat[name] = float((pm * pn + b * k) / (pn + k))
            else:
                pat[name] = float(b)
        stocks[t] = {"base": float(b), "pat": pat}
    return {"cols": list(cols), "ml": _lin(mdl), "weights": {m: float(v) for m, v in w.items()},
            "cal": _lin(cal) if cal is not None else None, "stocks": stocks}


def _sig(z: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def apply_model(M: dict, t: str, x, pat: str) -> float:
    """Odds for one stock from its feature vector and trend pattern (mirrored line for line in the app)."""
    S = M["stocks"][t]
    ml = M["ml"]
    p_ml = _sig(sum((x[i] - ml["mu"][i]) / ml["sd"][i] * ml["w"][i] for i in range(len(ml["w"]))) + ml["b"])
    b = S["base"]
    p_pat = S["pat"].get(pat, b)
    W = M["weights"]
    blend = W["base"] * b + W["ml"] * p_ml + W["pattern"] * p_pat
    c = M["cal"]
    if not c:
        return blend
    lg = lambda v: math.log(min(max(v, 1e-4), 1 - 1e-4) / (1 - min(max(v, 1e-4), 1 - 1e-4)))
    z = [lg(blend), lg(b)]
    return _sig(sum((z[i] - c["mu"][i]) / c["sd"][i] * c["w"][i] for i in range(2)) + c["b"])


def live_state(df: pd.DataFrame, market: pd.DataFrame | None) -> dict:
    """The running totals a phone needs to rebuild every signal for a new price without the history."""
    c = df["Close"].astype(float)
    delta = c.diff()
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    sig = (e12 - e26).ewm(span=9, adjust=False).mean()
    st = {
        "date": df.index[-1].strftime("%Y-%m-%d"), "last": float(c.iloc[-1]),
        "c5": float(c.iloc[-5]), "c20": float(c.iloc[-20]), "c60": float(c.iloc[-60]), "c63": float(c.iloc[-63]),
        "s49": float(c.iloc[-49:].sum()), "s199": float(c.iloc[-199:].sum()), "n199": int(min(199, len(c))),
        "hi251": float(c.iloc[-251:].max()),
        "r19": [float(v) for v in c.pct_change().iloc[-19:]],
        "e12": float(e12.iloc[-1]), "e26": float(e26.iloc[-1]), "sig": float(sig.iloc[-1]),
        "ag": float(delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]),
        "al": float((-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]),
    }
    if market is not None and len(market) > 250:
        m = market["Close"].reindex(df.index.union(market.index)).ffill().reindex(df.index)
        st.update({"m20": float(m.iloc[-20]), "m60": float(m.iloc[-60]), "ms199": float(market["Close"].iloc[-199:].sum()),
                   "mlast": float(market["Close"].iloc[-1]), "mdate": market.index[-1].strftime("%Y-%m-%d"),
                   "msma": float(market["Close"].iloc[-200:].mean())})
    return st


def live_features(st: dict, P: float, Mp: float | None = None) -> tuple[dict, str]:
    """Signals and trend pattern for a new day priced at P, from live_state. Mp is the market's price on a
    new market day, or None when the market has no new day (e.g. Bitcoin on a weekend)."""
    last = st["last"]
    sma50, sma200 = (st["s49"] + P) / 50, (st["s199"] + P) / 200
    r = st["r19"] + [P / last - 1]
    mean = sum(r) / len(r)
    vol = math.sqrt(sum((v - mean) ** 2 for v in r) / (len(r) - 1)) * math.sqrt(252)
    d = P - last
    ag = st["ag"] + (max(d, 0) - st["ag"]) / 14
    al = st["al"] + (max(-d, 0) - st["al"]) / 14
    rsi = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    e12 = st["e12"] + 2 / 13 * (P - st["e12"])
    e26 = st["e26"] + 2 / 27 * (P - st["e26"])
    macd = e12 - e26
    sig = st["sig"] + 2 / 10 * (macd - st["sig"])
    hi = max(st["hi251"], P)
    f = {"ret_5": P / st["c5"] - 1, "ret_20": P / st["c20"] - 1, "ret_60": P / st["c60"] - 1,
         "px_vs_sma50": P / sma50 - 1, "px_vs_sma200": P / sma200 - 1, "sma50_vs_sma200": sma50 / sma200 - 1,
         "rsi_14": (rsi - 50) / 50, "macd_hist": (macd - sig) / P, "vol_20": vol, "drawdown_252": P / hi - 1}
    if "m20" in st:
        msma = st["msma"] if Mp is None else (st["ms199"] + Mp) / 200
        Mp = st["mlast"] if Mp is None else Mp
        f["mkt_ret_20"] = Mp / st["m20"] - 1
        f["mkt_vs_sma200"] = Mp / msma - 1
        f["rel_60"] = (P / st["c60"] - 1) - (Mp / st["m60"] - 1)
    # trend pattern (same rules as analysis.pattern_series)
    sma200p = (st["s199"] + P) / (st["n199"] + 1)
    up, ret5, ret63, fh = P > sma200p, P / st["c5"] - 1, P / st["c63"] - 1, P / hi - 1
    pat = "sideways"
    if not up and ret63 < -0.05:
        pat = "downtrend"
    if not up and ret5 > 0.02:
        pat = "bounce"
    if up and ret5 < -0.02:
        pat = "pullback"
    if up and ret63 > 0.05 and ret5 >= 0:
        pat = "strong_up"
    if up and fh > -0.03:
        pat = "near_high"
    return f, pat


def build(histories: dict, market: pd.DataFrame | None, ppy: dict) -> tuple[dict, dict]:
    """Forecasts a week, a month and a year ahead for every stock with enough history."""
    res = {k: horizon_model(histories, market, ppy, m) for k, m in HORIZONS.items()}
    per = {}
    for k, r in res.items():
        for t, v in r.get("stocks", {}).items():
            per.setdefault(t, {})[k] = v
    summary = {k: {kk: r.get(kk) for kk in ("overall", "weights", "curve", "calib", "rows", "years")} for k, r in res.items() if r}
    summary["models"] = {k: r["model"] for k, r in res.items() if r.get("model")}
    summary["live"] = {t: live_state(df, market) for t, df in histories.items() if len(df) >= 260}
    return per, summary


def live_record(runs: list, histories: dict, ppy: dict) -> dict:
    """Grade the bot's real logged calls (made live, not replayed) once each time frame has passed."""
    out = {}
    for key, months in (("w", 12 / 52), ("m", 1.0), ("y", 12.0)):
        rows = []
        for r in runs:
            for t, calls in (r.get("ml") or {}).items():
                p = calls.get(key) if isinstance(calls, dict) else (calls if key == "m" else None)
                df = histories.get(t)
                if df is None or p is None:
                    continue
                c = df["Close"]
                pos = c.index.searchsorted(pd.Timestamp(r["date"]), side="right") - 1
                h = max(5, round(ppy.get(t, 252) * months / 12))
                if pos < 0 or pos + h >= len(c):
                    continue
                rows.append((float(p), float(c.iloc[pos + h] > c.iloc[pos])))
        if rows:
            p = np.array([x[0] for x in rows])
            y = np.array([x[1] for x in rows])
            out[key] = {"n": len(rows), "acc": _f(((p >= .5) == (y == 1)).mean()), "said": _f(p.mean()), "real": _f(y.mean())}
    return out
