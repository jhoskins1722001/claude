"""Build the JSON snapshot the phone dashboard displays."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone

import pandas as pd

from stockbot import predict

HORIZONS = (5, 20, 60)
SERIES_DAYS = 260  # about one trading year for the chart


def _r(x, n=4):
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


def _series(feat: pd.DataFrame, with_sma: bool) -> list[dict]:
    rows = []
    for idx, r in feat.tail(SERIES_DAYS).iterrows():
        row = {"d": idx.strftime("%Y-%m-%d"), "o": _r(r["Open"], 2), "h": _r(r["High"], 2),
               "l": _r(r["Low"], 2), "c": _r(r["Close"], 2)}
        if with_sma:
            row["s50"], row["s200"] = _r(r["sma50"], 2), _r(r["sma200"], 2)
        rows.append(row)
    return rows


def _quote(df: pd.DataFrame) -> dict:
    c = df["Close"]
    return {
        "close": _r(c.iloc[-1], 2),
        "prev_close": _r(c.iloc[-2], 2),
        "change_1d": _r(c.iloc[-1] / c.iloc[-2] - 1),
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "high_52w": _r(c.tail(252).max(), 2),
        "low_52w": _r(c.tail(252).min(), 2),
    }


def _prediction_dict(p: predict.Prediction) -> dict:
    d = asdict(p)
    d["indicators"] = {k: _r(v) for k, v in p.indicators.items()}
    d["prob_up"] = _r(p.prob_up)
    if p.backtest:
        d["backtest"] = {k: _r(v) for k, v in asdict(p.backtest).items()}
    return d


def build(etf: str, etf_df: pd.DataFrame, stock: str, stock_df: pd.DataFrame, backtest: bool = True) -> dict:
    main = predict.predict(etf_df, etf, horizon=20, backtest=backtest)
    horizons = []
    for h in HORIZONS:
        p = main if h == 20 else predict.predict(etf_df, etf, horizon=h, backtest=backtest)
        b = p.backtest
        horizons.append({
            "horizon": h, "prob_up": _r(p.prob_up), "signal": p.signal,
            "accuracy": _r(b.accuracy) if b else None,
            "baseline": _r(b.baseline_accuracy) if b else None,
        })

    stock_feat = predict.add_indicators(stock_df)
    s_last = stock_feat.iloc[-1]
    s_score, s_reasons = predict.technical_read(s_last)

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "etf": {
            "ticker": etf.upper(),
            "quote": _quote(etf_df),
            "prediction": _prediction_dict(main),
            "horizons": horizons,
            "series": _series(predict.add_indicators(etf_df), with_sma=True),
        },
        "stock": {
            "ticker": stock.upper(),
            "quote": _quote(stock_df),
            "trend": "Uptrend" if s_score >= 2 else "Downtrend" if s_score <= -2 else "Sideways",
            "trend_score": s_score,
            "reasons": s_reasons,
            "rsi": _r(s_last["rsi"], 1),
            "series": _series(stock_feat, with_sma=False),
        },
    }


def apply_ml(snap: dict, ana: dict) -> None:
    """Use the tested ML forecast as the ETF's odds everywhere, keeping the old single-stock model's number
    only for reference. The call (bullish/bearish) still needs the price trend to agree."""
    etf = snap["etf"]
    m = ((ana.get("stocks") or {}).get(etf["ticker"]) or {}).get("ml") or {}
    if not m.get("month"):
        return
    p = etf["prediction"]
    p["prob_up_model"] = p["prob_up"]
    p["prob_up"] = m["month"]["p"]
    score = p["trend_score"]
    p["signal"] = "BULLISH" if p["prob_up"] >= .55 and score >= 1 else "BEARISH" if p["prob_up"] <= .45 and score <= -1 else "NEUTRAL"
    mm = m["month"]
    p["backtest"] = {"n_predictions": mm.get("n"), "accuracy": mm.get("acc"), "baseline_accuracy": mm.get("always_up"), "up_precision": None}
    etf["horizons"] = [{"horizon": v["h"], "prob_up": v["p"], "signal": None, "accuracy": v.get("acc"), "baseline": v.get("always_up")}
                       for k, v in m.items() if k in ("week", "month", "year")]


def run_summary(snap: dict) -> dict:
    """Small per-day record for the signal history list."""
    p = snap["etf"]["prediction"]
    return {
        "date": snap["etf"]["quote"]["as_of"],
        "etf_close": snap["etf"]["quote"]["close"],
        "signal": p["signal"],
        "trend": p["trend"],
        "trend_score": p["trend_score"],
        "prob_up": p["prob_up"],
        "stock_close": snap["stock"]["quote"]["close"],
        "generated_at": snap["generated_at"],
    }


def dumps(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"))


DEFAULT_WATCH = {
    "VOO": "Vanguard S&P 500 ETF", "QQQ": "Invesco QQQ (Nasdaq-100)", "NVDA": "NVIDIA",
    "AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon", "GOOGL": "Alphabet",
    "META": "Meta Platforms", "TSLA": "Tesla", "AVGO": "Broadcom", "AMD": "AMD",
    "NFLX": "Netflix", "JPM": "JPMorgan Chase", "BRK-B": "Berkshire Hathaway",
    "COST": "Costco", "PLTR": "Palantir", "BTC-USD": "Bitcoin",
}


def watch_item(ticker: str, df: pd.DataFrame, name: str = "") -> dict:
    feat = predict.add_indicators(df)
    last = feat.iloc[-1]
    score, reasons = predict.technical_read(last)
    tail = feat.tail(SERIES_DAYS)
    c = feat["Close"]
    return {
        "ticker": ticker.upper(), "name": name,
        "close": _r(c.iloc[-1], 2), "change_1d": _r(c.iloc[-1] / c.iloc[-2] - 1) if len(c) > 1 else None,
        "as_of": feat.index[-1].strftime("%Y-%m-%d"),
        "trend": "Uptrend" if score >= 2 else "Downtrend" if score <= -2 else "Sideways",
        "trend_score": score,
        "reasons": [r for r in reasons if "nan" not in r],
        "rsi": _r(last["rsi"], 1), "ret_3m": _r(last["ret_60"]), "from_high": _r(last["drawdown_252"]),
        "d": [i.strftime("%Y-%m-%d") for i in tail.index],
        "o": [_r(v, 2) for v in tail["Open"]],
        "h": [_r(v, 2) for v in tail["High"]],
        "l": [_r(v, 2) for v in tail["Low"]],
        "c": [_r(v, 2) for v in tail["Close"]],
        "v": [int(v) if v == v else 0 for v in tail["Volume"]],
    }


def build_watch(histories: dict, names: dict | None = None, failed: list | None = None) -> dict:
    names = names or {}
    items = [watch_item(t, df, names.get(t, "")) for t, df in histories.items() if len(df) >= 30]
    # One dashboard document holds at most 256 KB: shorten chart history if a long watchlist would overflow it.
    keep = SERIES_DAYS
    while keep > 40 and len(dumps({"items": items})) > 240_000:
        keep -= 20
        for it in items:
            for k in ("d", "o", "h", "l", "c", "v"):
                it[k] = it[k][-keep:]
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "items": items,
        "failed": sorted(failed or []),
    }


def build_week(hourly: dict) -> dict:
    """Hourly OHLC for the 5D chart, one compact entry per ticker."""
    items = {}
    for t, df in hourly.items():
        if len(df) < 2:
            continue
        items[t.upper()] = {
            "t": [i.strftime("%Y-%m-%d %H:%M") for i in df.index],
            "o": [_r(v, 2) for v in df["Open"]], "h": [_r(v, 2) for v in df["High"]],
            "l": [_r(v, 2) for v in df["Low"]], "c": [_r(v, 2) for v in df["Close"]],
            "v": [int(v) if v == v else 0 for v in df["Volume"]],
        }
    return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "items": items}


def build_minutes(bars: dict) -> dict:
    """5-minute bars for the latest session, for the chart's Min view."""
    out = build_week(bars)
    return out


LONG_PERIODS = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3), "1Y": pd.DateOffset(years=1),
                "5Y": pd.DateOffset(years=5), "10Y": pd.DateOffset(years=10), "20Y": pd.DateOffset(years=20)}


def _ret_since(c: pd.Series, offset) -> float | None:
    then = c[c.index <= c.index[-1] - offset]
    return _r(c.iloc[-1] / then.iloc[-1] - 1) if len(then) else None


def _bars(df: pd.DataFrame, rule: str) -> dict:
    g = df.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    return {
        "t": [i.strftime("%Y-%m-%d") for i in g.index],
        "o": [_r(v, 2) for v in g["Open"]], "h": [_r(v, 2) for v in g["High"]],
        "l": [_r(v, 2) for v in g["Low"]], "c": [_r(v, 2) for v in g["Close"]],
        "v": [int(v) if v == v else 0 for v in g["Volume"]],
    }


def build_long(histories: dict) -> dict:
    """Weekly bars for 5 years, monthly bars for 20 years, and returns over 1M to 20Y."""
    items = {}
    for t, df in histories.items():
        if len(df) < 30:
            continue
        cut20 = df.index[-1] - pd.DateOffset(years=20)
        cut5 = df.index[-1] - pd.DateOffset(years=5)
        d20, d5 = df[df.index > cut20], df[df.index > cut5]
        c = df["Close"]
        rets = {k: _ret_since(c, off) for k, off in LONG_PERIODS.items()}
        rets["MAX"] = _r(c.iloc[-1] / c.iloc[0] - 1)
        weekly, monthly = _bars(d5, "W-FRI"), _bars(d20, "ME")
        # label each week by its last trading day, and each month by its last trading day
        weekly["t"] = [d5.index[d5.index <= pd.Timestamp(x)][-1].strftime("%Y-%m-%d") for x in weekly["t"]]
        monthly["t"] = [d20.index[d20.index <= pd.Timestamp(x)][-1].strftime("%Y-%m-%d") for x in monthly["t"]]
        items[t.upper()] = {"w": weekly, "m": monthly, "ret": rets,
                            "since": df.index[0].strftime("%Y-%m-%d"), "years": _r((df.index[-1] - df.index[0]).days / 365.25, 1)}
    return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "items": items}
