"""Technical ratings in the style of TradingView's "Technicals" page.

Twenty-six standard indicators each vote Buy (+1), Sell (-1) or Neutral (0) with the rules TradingView
publishes for its Technical Ratings: 15 moving averages (price above the average is Buy) and
11 oscillators (mostly Buy only when oversold and turning up, Sell when overbought and turning down).
Each group's rating is the average of its votes; the summary is the average of the two groups.
  rating >  0.5  Strong buy      0.1 < rating <= 0.5  Buy      -0.1 <= rating <= 0.1  Neutral
  rating < -0.5  Strong sell    -0.5 <= rating < -0.1  Sell

`series()` computes the ratings for every bar, so they can be backtested; `rate()` gives the
latest bar with each indicator's value and vote, for the app and the pilot's briefing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WORDS = ((0.5, "Strong buy"), (0.1, "Buy"), (-0.1, "Neutral"), (-0.5, "Sell"), (-9, "Strong sell"))


def word(r: float | None) -> str | None:
    if r is None or r != r:
        return None
    for cut, w in WORDS:
        if r > cut or (cut == -0.1 and r >= -0.1):
            return w
    return "Strong sell"


def _ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def _sma(s, n):
    return s.rolling(n).mean()


def _wma(s, n):
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    # no losses in the window: RSI is 100 (or 50 when the price hasn't moved at all)
    return r.mask(dn.eq(0) & up.gt(0), 100.0).mask(dn.eq(0) & up.eq(0), 50.0).where(d.notna())


def _vote(buy, sell, valid=None) -> pd.Series:
    v = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=buy.index)
    if valid is not None:
        v[~valid] = np.nan
    return v


def indicators(df: pd.DataFrame) -> tuple[dict, dict]:
    """({name: value series}, {name: vote series}) for every indicator, moving averages first."""
    c, h, l = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float)
    v = df["Volume"].astype(float) if "Volume" in df else pd.Series(np.nan, index=df.index)
    val, vote = {}, {}

    # ---- moving averages: Buy when the average is below the price
    mas = {}
    for n in (10, 20, 30, 50, 100, 200):
        mas[f"Exponential Moving Average ({n})"] = _ema(c, n).where(c.notna().cumsum() >= n)
        mas[f"Simple Moving Average ({n})"] = _sma(c, n)
    for name in [f"{k} Moving Average ({n})" for n in (10, 20, 30, 50, 100, 200) for k in ("Exponential", "Simple")]:
        m = mas[name]
        val[name], vote[name] = m, _vote(m < c, m > c, m.notna())
    conv = (h.rolling(9).max() + l.rolling(9).min()) / 2
    base = (h.rolling(26).max() + l.rolling(26).min()) / 2
    lead1 = ((conv + base) / 2).shift(25)
    lead2 = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(25)
    k = "Ichimoku Base Line (9, 26, 52, 26)"
    val[k] = base
    vote[k] = _vote((base < c) & (conv > base) & (lead1 > lead2) & (c > lead1),
                    (base > c) & (conv < base) & (lead1 < lead2) & (c < lead1), lead2.notna())
    if v.notna().sum() > 20 and (v > 0).any():
        vw = (c * v).rolling(20).sum() / v.rolling(20).sum()
        k = "Volume Weighted Moving Average (20)"
        val[k], vote[k] = vw, _vote(vw < c, vw > c, vw.notna())
    hma = _wma(2 * _wma(c, 4) - _wma(c, 9), 3)
    k = "Hull Moving Average (9)"
    val[k], vote[k] = hma, _vote(hma < c, hma > c, hma.notna())
    ma_names = list(val)

    # ---- oscillators
    rsi = _rsi(c)
    val["Relative Strength Index (14)"] = rsi
    vote["Relative Strength Index (14)"] = _vote((rsi < 30) & (rsi > rsi.shift()), (rsi > 70) & (rsi < rsi.shift()), rsi.notna())

    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    kfast = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    kk = _sma(kfast, 3)
    dd = _sma(kk, 3)
    val["Stochastic %K (14, 3, 3)"] = kk
    vote["Stochastic %K (14, 3, 3)"] = _vote((kk < 20) & (dd < 20) & (kk > dd), (kk > 80) & (dd > 80) & (kk < dd), dd.notna())

    tp = (h + l + c) / 3
    md = tp.rolling(20).apply(lambda x: float(np.mean(np.abs(x - x.mean()))), raw=True)
    cci = (tp - _sma(tp, 20)) / (0.015 * md.replace(0, np.nan))
    val["Commodity Channel Index (20)"] = cci
    vote["Commodity Channel Index (20)"] = _vote((cci < -100) & (cci > cci.shift()), (cci > 100) & (cci < cci.shift()), cci.notna())

    upm, dnm = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((upm > dnm) & (upm > 0), upm, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dnm > upm) & (dnm > 0), dnm, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False).mean().where(c.notna().cumsum() > 28)
    val["Average Directional Index (14)"] = adx
    vote["Average Directional Index (14)"] = _vote((adx > 20) & (pdi.shift() < mdi.shift()) & (pdi > mdi),
                                                   (adx > 20) & (pdi.shift() > mdi.shift()) & (pdi < mdi), adx.notna())

    mid = (h + l) / 2
    ao = _sma(mid, 5) - _sma(mid, 34)
    a1, a2 = ao.shift(), ao.shift(2)
    val["Awesome Oscillator"] = ao
    vote["Awesome Oscillator"] = _vote(((ao > 0) & (a1 < 0)) | ((ao > 0) & (a1 > 0) & (ao > a1) & (a2 > a1)),
                                       ((ao < 0) & (a1 > 0)) | ((ao < 0) & (a1 < 0) & (ao < a1) & (a2 < a1)), a2.notna())

    mom = c - c.shift(10)
    val["Momentum (10)"] = mom
    vote["Momentum (10)"] = _vote(mom > mom.shift(), mom < mom.shift(), mom.shift().notna())

    macd = _ema(c, 12) - _ema(c, 26)
    sig = _ema(macd, 9)
    ok = c.notna().cumsum() > 35
    val["MACD Level (12, 26)"] = macd.where(ok)
    vote["MACD Level (12, 26)"] = _vote(macd > sig, macd < sig, ok)

    r14 = rsi
    rng = r14.rolling(14).max() - r14.rolling(14).min()
    srsi = (100 * (r14 - r14.rolling(14).min()) / rng.replace(0, np.nan)).mask(rng.eq(0), 50.0)  # flat RSI: mid-scale
    sk = _sma(srsi, 3)
    sd = _sma(sk, 3)
    up_trend, down_trend = c > _sma(c, 50), c < _sma(c, 50)
    val["Stochastic RSI Fast (3, 3, 14, 14)"] = sk
    vote["Stochastic RSI Fast (3, 3, 14, 14)"] = _vote(down_trend & (sk < 20) & (sd < 20) & (sk > sd),
                                                       up_trend & (sk > 80) & (sd > 80) & (sk < sd), sd.notna())

    wr = -100 * (hh - c) / (hh - ll).replace(0, np.nan)
    val["Williams Percent Range (14)"] = wr
    vote["Williams Percent Range (14)"] = _vote((wr < -80) & (wr > wr.shift()), (wr > -20) & (wr < wr.shift()), wr.notna())

    e13 = _ema(c, 13)
    bbp = (h - e13) + (l - e13)
    val["Bull Bear Power"] = bbp.where(c.notna().cumsum() > 13)
    vote["Bull Bear Power"] = _vote(up_trend & (bbp < 0) & (bbp > bbp.shift()),
                                    down_trend & (bbp > 0) & (bbp < bbp.shift()), _sma(c, 50).notna())

    bp = c - pd.concat([l, c.shift()], axis=1).min(axis=1)
    trr = pd.concat([h, c.shift()], axis=1).max(axis=1) - pd.concat([l, c.shift()], axis=1).min(axis=1)
    avg = lambda n: bp.rolling(n).sum() / trr.rolling(n).sum().replace(0, np.nan)
    uo = 100 * (4 * avg(7) + 2 * avg(14) + avg(28)) / 7
    val["Ultimate Oscillator (7, 14, 28)"] = uo
    vote["Ultimate Oscillator (7, 14, 28)"] = _vote(uo > 70, uo < 30, uo.notna())

    groups = {"ma": ma_names, "osc": [k for k in val if k not in ma_names]}
    return val, vote, groups


def series(df: pd.DataFrame) -> pd.DataFrame:
    """Per bar: ma, osc and summary ratings (-1..1)."""
    _, vote, g = indicators(df)
    V = pd.DataFrame(vote)
    ma, osc = V[g["ma"]].mean(axis=1), V[g["osc"]].mean(axis=1)
    return pd.DataFrame({"ma": ma, "osc": osc, "summary": (ma + osc) / 2})


def _group(vote_row: pd.Series, names: list) -> dict:
    v = vote_row[names].dropna()
    r = float(v.mean()) if len(v) else None
    return {"rating": None if r is None else round(r, 3), "word": word(r),
            "sell": int((v < 0).sum()), "neutral": int((v == 0).sum()), "buy": int((v > 0).sum())}


def rate(df: pd.DataFrame) -> dict | None:
    """The latest bar's ratings with every indicator's value and vote."""
    if df is None or len(df) < 60:
        return None
    val, vote, g = indicators(df)
    V = pd.DataFrame(vote).iloc[-1]
    X = pd.DataFrame(val).iloc[-1]
    ma, osc = _group(V, g["ma"]), _group(V, g["osc"])
    s = None if ma["rating"] is None or osc["rating"] is None else (ma["rating"] + osc["rating"]) / 2
    act = {1.0: "Buy", -1.0: "Sell", 0.0: "Neutral"}
    rows = lambda names: [[n, None if X[n] != X[n] else round(float(X[n]), 4), act.get(V[n])] for n in names]
    return {"summary": {"rating": None if s is None else round(s, 3), "word": word(s),
                        "sell": ma["sell"] + osc["sell"], "neutral": ma["neutral"] + osc["neutral"], "buy": ma["buy"] + osc["buy"]},
            "osc": osc, "ma": ma, "osc_rows": rows(g["osc"]), "ma_rows": rows(g["ma"]),
            "as_of": str(df.index[-1])[:10]}


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Daily bars to weekly bars (weeks ending Friday)."""
    return df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])


def backtest(histories: dict, horizons=(5, 21), since: str = "2014-01-01") -> dict:
    """How often each rating level was followed by a gain, pooled over the watchlist, against the base rate."""
    rows = []
    for t, df in histories.items():
        if df is None or len(df) < 260:
            continue
        r = series(df)["summary"]
        c = df["Close"].astype(float)
        fr = {h: c.shift(-h) / c - 1 for h in horizons}
        d = pd.DataFrame({"r": r, **{f"f{h}": fr[h] for h in horizons}})
        d = d[d.index >= since].dropna()
        d["t"] = t
        rows.append(d)
    if not rows:
        return {}
    D = pd.concat(rows)
    D["w"] = D["r"].map(word)
    out = {"n": int(len(D)), "since": since, "symbols": len(rows), "levels": {}, "base": {}}
    for h in horizons:
        out["base"][h] = {"up": round(float((D[f"f{h}"] > 0).mean()), 4), "mean": round(float(D[f"f{h}"].mean()), 5)}
    for _, w in WORDS:
        S = D[D["w"] == w]
        if len(S) < 50:
            continue
        out["levels"][w] = {"n": int(len(S)), **{h: {"up": round(float((S[f"f{h}"] > 0).mean()), 4),
                                                     "mean": round(float(S[f"f{h}"].mean()), 5)} for h in horizons}}
    return out
