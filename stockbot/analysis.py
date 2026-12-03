"""Evidence-based odds: what historically happened after setups like today's.

Nothing here predicts with certainty. Every number is measured from the stock's own past
and comes with how many past cases it rests on, so a reader can judge how much to trust it.

- setup_odds:   find past days in the same trend pattern, measure the next month
- long_term:    how holding for a year has gone historically (win rate, typical gain, worst drop)
- swing:        today's swing-trade setup (if any) with entry/stop/target, and how often that
                setup reached the target before the stop in the past
- options:      what the options market implies (expected move, rich/cheap vs realized moves)
- track_record: the bot grades its own past odds against what actually happened (calibration),
                and odds are shrunk toward the stock's base rate when evidence is thin
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from stockbot import predict

HORIZON = 21  # trading days, about one month
PATTERN_NAMES = {
    "near_high": "Near its 1-year high", "strong_up": "Strong uptrend", "pullback": "Pullback in an uptrend",
    "bounce": "Bounce in a downtrend", "downtrend": "Downtrend", "sideways": "Sideways",
}


def _f(x, n=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


def pattern_series(df: pd.DataFrame) -> pd.Series:
    """The trend pattern on every day, using only data up to that day (no look-ahead)."""
    c = df["Close"]
    sma200 = c.rolling(200, min_periods=120).mean()
    ret5, ret63 = c.pct_change(5), c.pct_change(63)
    high = c.rolling(252, min_periods=60).max()
    long_up = c > sma200
    from_high = c / high - 1
    pat = pd.Series("sideways", index=c.index, dtype=object)
    pat[(~long_up) & (ret63 < -0.05)] = "downtrend"
    pat[(~long_up) & (ret5 > 0.02)] = "bounce"
    pat[long_up & (ret5 < -0.02)] = "pullback"
    pat[long_up & (ret63 > 0.05) & (ret5 >= 0)] = "strong_up"
    pat[long_up & (from_high > -0.03)] = "near_high"
    pat[sma200.isna()] = None
    return pat


def shrink(p_setup: float, n: int, p_base: float, k: int = 20) -> float:
    """Blend a setup's win rate with the stock's overall rate; thin evidence leans on the base rate."""
    w = n / (n + k)
    return w * p_setup + (1 - w) * p_base


def per_year(df: pd.DataFrame) -> int:
    """Trading days per year for this asset: about 252 for stocks, 365 for Bitcoin."""
    idx = df.index
    recent = idx[idx > idx[-1] - pd.DateOffset(years=1)]
    return max(200, min(366, len(recent)))


def setup_odds(df: pd.DataFrame, horizon: int | None = None) -> dict | None:
    c = df["Close"]
    horizon = horizon or round(per_year(df) / 12)
    if len(c) < 260:
        return None
    pat = pattern_series(df)
    fwd = c.shift(-horizon) / c - 1
    today = pat.iloc[-1]
    hist = pd.DataFrame({"p": pat, "f": fwd}).iloc[:-horizon].dropna()
    if hist.empty or today is None:
        return None
    base_up = float((hist["f"] > 0).mean())
    same = hist[hist["p"] == today]["f"]
    n = int(len(same))
    if n < 10:
        return {"pattern": today, "name": PATTERN_NAMES.get(today, today), "n": n, "base_up": _f(base_up)}
    p_up = float((same > 0).mean())
    return {
        "pattern": today, "name": PATTERN_NAMES.get(today, today), "n": n, "horizon": horizon,
        "p_up_raw": _f(p_up), "p_up": _f(shrink(p_up, n, base_up)), "base_up": _f(base_up),
        "median": _f(same.median()), "p10": _f(same.quantile(.1)), "p90": _f(same.quantile(.9)),
    }


def long_term(df: pd.DataFrame) -> dict | None:
    c = df["Close"].dropna()
    if len(c) < 400:
        return None
    ppy = per_year(df)
    yr = (c.shift(-ppy) / c - 1).dropna()
    years = (c.index[-1] - c.index[0]).days / 365.25
    cagr = (c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1 if years > 1 else None
    dd = c / c.cummax() - 1
    vol = float(c.pct_change().std() * math.sqrt(ppy))
    win = float((yr > 0).mean())
    rating = ("Strong record" if win >= .75 and (cagr or 0) > .10 else
              "Weak record" if win < .55 or (cagr or 0) < .02 else "Mixed record")
    return {
        "years": _f(years, 1), "win_1y": _f(win), "median_1y": _f(yr.median()), "p10_1y": _f(yr.quantile(.1)),
        "p90_1y": _f(yr.quantile(.9)), "cagr": _f(cagr), "max_drawdown": _f(dd.min()), "vol": _f(vol),
        "rating": rating, "samples": int(len(yr)),
    }


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _setup_flags(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    rsi = predict.rsi(c)
    prior_high = c.shift(1).rolling(20).max()
    return pd.DataFrame({
        "pullback": (c > sma200) & (sma50 > sma200) & (c.pct_change(5) < -0.02) & (rsi.between(30, 50)),
        "breakout": (c > prior_high) & (c > sma50) & (sma50 > sma200),
        "oversold": rsi < 30,
    })


SWING_TEXT = {
    "pullback": ("Pullback in an uptrend", "The long-term trend is up and the price has dipped. Swing traders often look to buy dips like this."),
    "breakout": ("Breakout", "The price just closed above its highest level of the past month while trending up."),
    "oversold": ("Oversold bounce", "The price fell fast (RSI under 30). These sometimes snap back, but can keep falling."),
}


def swing(df: pd.DataFrame, look: int = 15, stop_atr: float = 2.0, target_atr: float = 3.0) -> dict:
    """Today's swing setup with levels, and how that setup played out in this stock's past."""
    if len(df) < 260:
        return {"setup": None}
    flags, atr = _setup_flags(df), _atr(df)
    today = next((k for k in ("breakout", "pullback", "oversold") if bool(flags[k].iloc[-1])), None)
    if not today:
        return {"setup": None}
    hi, lo, c = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    wins = losses = 0
    days = []
    idx = np.where(flags[today].to_numpy())[0]
    last_used = -99
    for i in idx[:-1]:
        if i + look >= len(c) or i - last_used < 5 or np.isnan(atr.iloc[i]):
            continue
        last_used = i
        entry, a = c[i], float(atr.iloc[i])
        stop, target = entry - stop_atr * a, entry + target_atr * a
        for j in range(i + 1, i + look + 1):
            if lo[j] <= stop:
                losses += 1
                days.append(j - i)
                break
            if hi[j] >= target:
                wins += 1
                days.append(j - i)
                break
    entry, a = float(c[-1]), float(atr.iloc[-1])
    n = wins + losses
    name, why = SWING_TEXT[today]
    return {
        "setup": today, "name": name, "why": why, "entry": _f(entry, 2), "stop": _f(entry - stop_atr * a, 2),
        "target": _f(entry + target_atr * a, 2), "risk_reward": round(target_atr / stop_atr, 1), "window_days": look,
        "past_cases": n, "hit_rate": _f(wins / n) if n else None, "avg_days": _f(sum(days) / len(days), 1) if days else None,
    }


def options(ticker: str, price: float, realized_vol: float | None, target_days: int = 30, recent_vol: float | None = None) -> dict | None:
    """Read the options market: expected move by an expiration about a month out, and rich/cheap."""
    try:
        import yfinance as yf
        from datetime import date

        tk = yf.Ticker(ticker)
        exps = list(tk.options or [])
        if not exps:
            return None
        today = date.today()
        exp = min(exps, key=lambda e: abs((date.fromisoformat(e) - today).days - target_days))
        dte = max(1, (date.fromisoformat(exp) - today).days)
        ch = tk.option_chain(exp)
        calls, puts = ch.calls, ch.puts
        if calls.empty or puts.empty:
            return None
        atm_c = calls.iloc[(calls["strike"] - price).abs().argsort()[:2]]
        atm_p = puts.iloc[(puts["strike"] - price).abs().argsort()[:2]]
        iv = float(pd.concat([atm_c["impliedVolatility"], atm_p["impliedVolatility"]]).median())
        if not iv or iv <= 0 or iv > 5:
            return None
        move = price * iv * math.sqrt(dte / 365)
        oi_c, oi_p = float(calls["openInterest"].fillna(0).sum()), float(puts["openInterest"].fillna(0).sum())
        ratio = iv / realized_vol if realized_vol else None
        return {
            "expiration": exp, "days": dte, "iv": _f(iv), "expected_move": _f(move, 2), "move_pct": _f(move / price),
            "low": _f(price - move, 2), "high": _f(price + move, 2), "realized_vol": _f(realized_vol), "recent_vol": _f(recent_vol),
            "iv_vs_realized": _f(ratio, 2),
            "pricing": None if ratio is None else "expensive" if ratio > 1.25 else "cheap" if ratio < 0.85 else "fair",
            "put_call_oi": _f(oi_p / oi_c, 2) if oi_c else None,
        }
    except Exception:
        return None


def track_record(histories: dict, horizon: int = HORIZON, lookback: int = 252, step: int = 5) -> dict:
    """Replay the past year: at each point, compute odds from earlier data only, then check what happened."""
    rows = []
    for t, df in histories.items():
        c = df["Close"]
        if len(c) < 400:
            continue
        h = round(per_year(df) / 12) if horizon == HORIZON else horizon  # "a month" in this asset's trading days
        pat = pattern_series(df).to_numpy()
        fwd = (c.shift(-h) / c - 1).to_numpy()
        n_days = len(c)
        start = max(260, n_days - h - lookback)
        for d in range(start, n_days - h, step):
            known = slice(0, d - h)  # outcomes that were already known on day d
            p_now = pat[d]
            if p_now is None:
                continue
            past_p, past_f = pat[known], fwd[known]
            ok = ~pd.isna(past_f) & (past_p != None)  # noqa: E711
            if ok.sum() < 50:
                continue
            base = float((past_f[ok] > 0).mean())
            same = ok & (past_p == p_now)
            n = int(same.sum())
            p = shrink(float((past_f[same] > 0).mean()), n, base) if n else base
            rows.append((p, fwd[d] > 0, base))
    if not rows:
        return {"n": 0}
    p = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows], dtype=float)
    b = np.array([r[2] for r in rows])
    buckets = []
    for lo_, hi_ in ((0, .45), (.45, .55), (.55, .65), (.65, .75), (.75, 1.01)):
        m = (p >= lo_) & (p < hi_)
        if m.sum() >= 15:
            buckets.append({"range": f"{int(lo_ * 100)}–{min(100, int(hi_ * 100))}%", "said": _f(p[m].mean()), "happened": _f(y[m].mean()), "n": int(m.sum())})
    return {
        "n": int(len(rows)), "hit": _f(((p >= .5) == (y == 1)).mean()), "always_up": _f(y.mean()),
        "brier": _f(((p - y) ** 2).mean()), "brier_base": _f(((b - y) ** 2).mean()), "buckets": buckets, "horizon": horizon,
    }


def calibrate(p: float, buckets: list, k: int = 60) -> float:
    """Learn from the report card: pull odds toward what actually happened when the bot said similar things."""
    for b in buckets:
        lo, hi = [int(x.rstrip('%')) / 100 for x in b["range"].split("–")]
        if lo <= p < (hi if hi < 1 else 1.01) and b.get("happened") is not None:
            w = b["n"] / (b["n"] + k)
            return w * b["happened"] + (1 - w) * p
    return p


def options_retry(ticker: str, price: float, rv_year, rv_month, tries: int = 3) -> dict | None:
    """Yahoo sometimes refuses bursts of requests; pause and retry a couple of times."""
    import time

    for k in range(tries):
        got = options(ticker, price, rv_year, recent_vol=rv_month)
        if got:
            return got
        time.sleep(1.5 * (k + 1))
    return None


def tech_ratings(df: pd.DataFrame) -> dict | None:
    """TradingView-style technical ratings on daily and weekly bars (see technicals.py)."""
    from stockbot import technicals

    try:
        return {"d": technicals.rate(df), "w": technicals.rate(technicals.weekly(df))}
    except Exception:  # a rating must never stop the refresh
        return None


def build(histories: dict, prices: dict | None = None, with_options: bool = True, runs: list | None = None,
          long_histories: dict | None = None) -> dict:
    from stockbot import ml

    prices = prices or {}
    track = track_record(histories)
    ppy_all = {t: per_year(df) for t, df in histories.items()}
    lh = long_histories or histories
    lppy = {t: per_year(df) for t, df in lh.items()}
    models, ml_summary = ml.build(lh, lh.get("VOO"), lppy)
    out = {}
    for t, df in histories.items():
        price = prices.get(t) or float(df["Close"].iloc[-1])
        rets, ppy = df["Close"].pct_change(), per_year(df)
        rv_year = float(rets.tail(ppy).std() * math.sqrt(ppy)) if len(df) > 60 else None
        rv_month = float(rets.tail(ppy // 12).std() * math.sqrt(ppy)) if len(df) > 32 else None
        odds = setup_odds(df)
        if odds and odds.get("p_up") is not None:
            odds["p_up_learned"] = _f(calibrate(odds["p_up"], track.get("buckets", [])))
        out[t] = {
            "odds": odds, "long": long_term(df), "swing": swing(df),
            "options": options_retry(t, price, rv_year, rv_month) if with_options and not t.startswith("^") and not t.endswith("-USD") else None,
            "ml": models.get(t),
            "tech": tech_ratings(df),
        }
    return {"stocks": out, "track": track, "ml": ml_summary, "ml_live": ml.live_record(runs or [], histories, ppy_all)}
