"""Strategy lab: backtests of common trading strategies on the watchlist, scored against holding VOO.

Every strategy uses fixed, textbook settings (nothing tuned on this data) and decides at a bar's close
what to hold for the next bar, so it never sees the future. Costs: 0.05% per buy or sell.

Daily strategies run on every watchlist stock, each stock getting an equal slice of the money
(stocks with no history yet sit out). The "last 3 years" columns re-score each strategy on only
the most recent three years, which is the closest thing here to data the rules were never fitted to.

Day-trade strategies use 5-minute bars, which Yahoo only keeps for about 60 days: far too short to
trust, so the app shows them separately with that warning.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

COST = 0.0005
START = 10_000.0
SINCE = "2014-01-01"
UNSEEN_YEARS = 3
BENCH = "VOO"


# ---------- daily signals: each returns a 0/1 position decided at that day's close ----------

def _sma(c, n):
    return c.rolling(n).mean()


def _rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _state(enter: pd.Series, leave: pd.Series, hold_days: int | None = None) -> pd.Series:
    """Turn entry and exit conditions into a held position (enter when flat, leave when held)."""
    e, x = enter.fillna(False).to_numpy(bool), leave.fillna(False).to_numpy(bool)
    pos, held, days = np.zeros(len(e)), False, 0
    for i in range(len(e)):
        if held:
            days += 1
            if x[i] or (hold_days and days >= hold_days):
                held = False
        elif e[i]:
            held, days = True, 0
        pos[i] = 1.0 if held else 0.0
    return pd.Series(pos, index=enter.index)


def sig_hold(df):
    return pd.Series(1.0, index=df.index)


def sig_trend200(df):
    c = df["Close"]
    return (c > _sma(c, 200)).astype(float)


def sig_golden(df):
    c = df["Close"]
    return (_sma(c, 50) > _sma(c, 200)).astype(float)


def sig_breakout(df):
    c = df["Close"]
    return _state(c > c.shift(1).rolling(20).max(), c < c.shift(1).rolling(10).min())


def sig_rsi2(df):
    c = df["Close"]
    return _state((_rsi(c, 2) < 10) & (c > _sma(c, 200)), c > _sma(c, 5))


def sig_bollinger(df):
    c = df["Close"]
    mid, sd = _sma(c, 20), c.rolling(20).std()
    return _state(c < mid - 2 * sd, c > mid)


def sig_macd(df):
    c = df["Close"]
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return (macd > macd.ewm(span=9, adjust=False).mean()).astype(float)


def sig_dip3(df):
    c = df["Close"]
    down = c < c.shift(1)
    return _state(down & down.shift(1, fill_value=False) & down.shift(2, fill_value=False),
                  pd.Series(False, index=c.index), hold_days=5)


PER_STOCK = [
    ("hold", "Buy and hold the list", "Buy every stock on the list and never sell.", sig_hold),
    ("trend200", "Above the 200-day average", "Own a stock only while it closes above its 200-day average.", sig_trend200),
    ("golden", "Golden cross (50 / 200)", "Own a stock while its 50-day average is above its 200-day average.", sig_golden),
    ("breakout", "20-day breakout", "Buy on a close above the last 20 days' high; sell on a close below the last 10 days' low.", sig_breakout),
    ("macd", "MACD crossover", "Own a stock while its MACD line is above its signal line.", sig_macd),
    ("rsi2", "RSI(2) dip in an uptrend", "Buy when 2-day RSI drops under 10 and the stock is above its 200-day average; sell when it closes above its 5-day average.", sig_rsi2),
    ("bollinger", "Bollinger band bounce", "Buy on a close under the lower band (20 days, 2 deviations); sell back at the middle band.", sig_bollinger),
    ("tech", "Technical rating (TradingView-style)", "Own a stock while its daily technical rating (26 indicators: moving averages and oscillators) is Buy or Strong buy.", lambda df: sig_tech(df)),
    ("dip3", "Buy after 3 down days", "Buy after three lower closes in a row; sell five days later.", sig_dip3),
]


def sig_tech(df):
    from stockbot import technicals

    return (technicals.series(df)["summary"] >= 0.1).astype(float)


def _sleeve(df: pd.DataFrame, pos: pd.Series) -> tuple[pd.Series, list[float]]:
    """Daily returns of holding `pos` (decided yesterday) in one stock, after costs, plus each closed trade's return."""
    r = df["Close"].pct_change().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    out = held * r - (held - held.shift(1).fillna(0.0)).abs() * COST
    trades, entry = [], None
    c = df["Close"].to_numpy()
    p = pos.to_numpy()
    for i in range(len(p)):
        if p[i] and entry is None:
            entry = c[i]
        elif not p[i] and entry is not None:
            trades.append(c[i] / entry * (1 - COST) ** 2 - 1)
            entry = None
    return out, trades


def _equal_weight(rets: dict[str, pd.Series], index: pd.DatetimeIndex) -> pd.Series:
    frame = pd.DataFrame({t: s.reindex(index) for t, s in rets.items()})
    return frame.mean(axis=1, skipna=True).fillna(0.0)


def _momentum(closes: pd.DataFrame, top: int = 5) -> tuple[pd.Series, list[float]]:
    """Each month, hold the `top` stocks with the best 12-month return (skipping the last month)."""
    r = closes.pct_change()
    score = closes.shift(21) / closes.shift(252) - 1
    month_end = closes.index.to_series().groupby(closes.index.to_period("M")).transform("max") == closes.index.to_series()
    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    cur = pd.Series(0.0, index=closes.columns)
    for d in closes.index:
        if month_end[d]:
            s = score.loc[d].dropna()
            if len(s) >= top:
                best = s.nlargest(top).index
                new = pd.Series(0.0, index=closes.columns)
                new[best] = 1.0 / top
                cur = new
        weights.loc[d] = cur
    held = weights.shift(1).fillna(0.0)
    turnover = (held - held.shift(1).fillna(0.0)).abs().sum(axis=1)
    return (held * r.fillna(0.0)).sum(axis=1) - turnover * COST, []


def _dual_momentum(voo: pd.DataFrame) -> tuple[pd.Series, list[float]]:
    c = voo["Close"]
    pos = (c / c.shift(252) - 1 > 0).astype(float)
    return _sleeve(voo, pos)


def _stats(ret: pd.Series, bench: pd.Series, trades: list[float] | None, exposure: float | None) -> dict:
    eq = START * (1 + ret).cumprod()
    years = max((ret.index[-1] - ret.index[0]).days / 365.25, 1e-9)
    dd = float((eq / eq.cummax() - 1).min())
    cut = ret.index[-1] - pd.DateOffset(years=UNSEEN_YEARS)
    recent, brecent = ret[ret.index > cut], bench[bench.index > cut]
    out = {
        "end": round(float(eq.iloc[-1])),
        "total": round(float(eq.iloc[-1] / START - 1), 4),
        "cagr": round(float((eq.iloc[-1] / START) ** (1 / years) - 1), 4),
        "max_dd": round(dd, 4),
        "recent": round(float((1 + recent).prod() - 1), 4),
        "recent_bench": round(float((1 + brecent).prod() - 1), 4),
    }
    if trades is not None:
        out["trades"] = len(trades)
        out["win"] = round(sum(t > 0 for t in trades) / len(trades), 3) if trades else None
    if exposure is not None:
        out["in_market"] = round(exposure, 3)
    return out


def _curve(ret: pd.Series) -> list[int]:
    eq = START * (1 + ret).cumprod()
    return [round(float(v)) for v in eq.resample("W-FRI").last().ffill()]


def build_daily(histories: dict[str, pd.DataFrame]) -> dict | None:
    if BENCH not in histories:
        return None
    index = histories[BENCH][histories[BENCH].index >= SINCE].index
    # every stock (and Bitcoin, which also trades on weekends) is scored on the market's trading days
    hist = {t: df.reindex(index).ffill(limit=5).dropna(subset=["Close"]) for t, df in histories.items()}
    hist = {t: df for t, df in hist.items() if len(df) > 260}
    bench = hist[BENCH]["Close"].pct_change().reindex(index).fillna(0.0)
    rows = []

    def add(key, name, desc, ret, trades=None, exposure=None):
        ret = ret.reindex(index).fillna(0.0)
        rows.append({"key": key, "name": name, "desc": desc, **_stats(ret, bench, trades, exposure), "curve": _curve(ret)})

    add("voo", "Buy and hold VOO", "Put everything in VOO (the S&P 500) and never sell. This is the bar to beat.", bench, exposure=1.0)
    for key, name, desc, fn in PER_STOCK:
        sleeves, trades, expo = {}, [], []
        for t, df in hist.items():
            pos = fn(df)
            sleeves[t], tr = _sleeve(df, pos)
            trades += tr
            expo.append(float(pos.mean()))
        add(key, name, desc, _equal_weight(sleeves, index), trades if key != "hold" else None, float(np.mean(expo)))
    closes = pd.DataFrame({t: df["Close"] for t, df in hist.items()}).reindex(index).ffill(limit=5)
    mret, _ = _momentum(closes)
    add("momentum", "Momentum: top 5 each month", "Each month, hold the 5 stocks with the best past-year return (skipping the latest month).", mret)
    dret, dtr = _dual_momentum(hist[BENCH])
    add("dual", "VOO or cash (12-month trend)", "Hold VOO while its past-year return is positive; otherwise sit in cash.", dret, dtr)

    weeks = hist[BENCH]["Close"].resample("W-FRI").last().index
    return {"since": index[0].strftime("%Y-%m-%d"), "until": index[-1].strftime("%Y-%m-%d"),
            "weeks": [d.strftime("%Y-%m-%d") for d in weeks], "rows": rows}


# ---------- day trades on 5-minute bars ----------

def _day_trades(day: pd.DataFrame, kind: str) -> list[float]:
    """Returns of each trade one strategy makes in one stock on one day (flat by the close)."""
    c, h, l, v = (day[k].to_numpy() for k in ("Close", "High", "Low", "Volume"))
    tm = [d.strftime("%H:%M") for d in day.index]
    n, res = len(c), []
    if n < 30:
        return res
    if kind == "orb":
        hi, lo = h[:3].max(), l[:3].min()
        for i in range(3, n):
            if tm[i] >= "15:55":
                break
            if c[i] > hi:
                stop = lo
                for j in range(i + 1, n):
                    if l[j] <= stop:
                        res.append(stop / c[i] * (1 - COST) ** 2 - 1)
                        break
                    if tm[j] >= "15:55" or j == n - 1:
                        res.append(c[j] / c[i] * (1 - COST) ** 2 - 1)
                        break
                break
        return res
    if kind == "vwap":
        typ = (h + l + c) / 3
        vol = np.where(v > 0, v, 1.0)
        vw = np.cumsum(typ * vol) / np.cumsum(vol)
        entry = None
        for i in range(1, n):
            last = tm[i] >= "15:55" or i == n - 1
            if entry is None and not last and tm[i] >= "10:00" and c[i] > vw[i] and c[i - 1] <= vw[i - 1] and len(res) < 3:
                entry = c[i]
            elif entry is not None and (c[i] < vw[i] or last):
                res.append(c[i] / entry * (1 - COST) ** 2 - 1)
                entry = None
            if last:
                break
        return res
    if kind == "bbrsi":
        s = pd.Series(c)
        mid, sd = s.rolling(20).mean().to_numpy(), s.rolling(20).std().to_numpy()
        rsi = _rsi(s, 14).to_numpy()
        entry = None
        for i in range(20, n):
            last = tm[i] >= "15:55" or i == n - 1
            if entry is None and not last and c[i] < mid[i] - 2 * sd[i] and rsi[i] < 30:
                entry = c[i]
            elif entry is not None and (c[i] >= mid[i] or last):
                res.append(c[i] / entry * (1 - COST) ** 2 - 1)
                entry = None
            if last:
                break
        return res
    return res


INTRADAY = [
    ("orb", "Opening range breakout", "Buy when price breaks above the first 15 minutes' high; stop at that range's low; out by the close."),
    ("vwap", "VWAP reclaim", "After 10 AM, buy when price crosses back above the day's VWAP; sell when it falls below or at the close."),
    ("bbrsi", "Bollinger + RSI dip", "Buy when price closes under the lower Bollinger band with RSI under 30; sell at the middle band or the close."),
]


def build_intraday(bars: dict[str, pd.DataFrame], voo_daily: pd.DataFrame | None) -> dict | None:
    bars = {t: df for t, df in bars.items() if len(df) > 200 and t != "BTC-USD"}
    if not bars:
        return None
    days = sorted({d.strftime("%Y-%m-%d") for df in bars.values() for d in df.index})
    rows = []
    for key, name, desc in INTRADAY:
        per_day, trades = {d: [] for d in days}, []
        for t, df in bars.items():
            for d, day in df.groupby(df.index.strftime("%Y-%m-%d")):
                tr = _day_trades(day, key)
                trades += tr
                per_day[d].append(sum(tr))
        ret = pd.Series({d: (np.mean(v) if v else 0.0) for d, v in per_day.items()})
        eq = START * (1 + ret).cumprod()
        rows.append({"key": key, "name": name, "desc": desc, "end": round(float(eq.iloc[-1])),
                     "total": round(float(eq.iloc[-1] / START - 1), 4),
                     "max_dd": round(float((eq / eq.cummax() - 1).min()), 4),
                     "trades": len(trades), "win": round(sum(x > 0 for x in trades) / len(trades), 3) if trades else None,
                     "curve": [round(float(x)) for x in eq]})
    bench = None
    if voo_daily is not None and len(voo_daily):
        c = voo_daily["Close"]
        c = c[c.index >= days[0]]
        if len(c) > 1:
            bench = round(float(c.iloc[-1] / c.iloc[0] - 1), 4)
    return {"days": days, "stocks": len(bars), "voo": bench, "rows": rows}


def build(histories: dict[str, pd.DataFrame], intraday: dict[str, pd.DataFrame] | None = None, date: str = "") -> dict:
    daily = build_daily(histories)
    intra = build_intraday(intraday or {}, histories.get(BENCH)) if intraday else None
    out = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "date": date,
           "tickers": sorted(histories), "cost": COST, "daily": daily, "intraday": intra}
    try:  # does the technical rating predict anything? pooled over the list since 2014
        from stockbot import technicals

        h10 = {t: df[df.index >= "2012-01-01"] for t, df in histories.items()}
        out["tech_test"] = {"daily": technicals.backtest(h10, (5, 21)),
                            "weekly": technicals.backtest({t: technicals.weekly(df) for t, df in h10.items()}, (4, 13))}
    except Exception:
        pass
    if daily:
        rows = [r for r in daily["rows"] if r["key"] != "voo"]
        voo = next(r for r in daily["rows"] if r["key"] == "voo")
        out["summary"] = {"tested": len(rows), "up": sum(r["total"] > 0 for r in rows),
                          "beat_voo": sum(r["end"] > voo["end"] for r in rows),
                          "beat_voo_recent": sum(r["recent"] > voo["recent"] for r in rows)}
    return _clean(out)


def _clean(x):
    """JSON-safe: NaN and infinities become null."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x
