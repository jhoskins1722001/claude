"""The bot's status report: a plain-English read of the market, written from the data.

Every sentence comes from a measured fact (prices, averages, streaks, changes since the
last report). Nothing is invented; when there is nothing notable to say, a section is left out.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from stockbot import predict

PATTERNS = {
    "near_high": ("Near its 1-year high", "up", "Trading within 3% of its highest price of the past year."),
    "strong_up": ("Strong uptrend", "up", "Above its 1-year average, up over 3 months, and still rising this week."),
    "pullback": ("Pullback in an uptrend", "mid", "The long-term trend is up, but it has dipped over the past week."),
    "bounce": ("Bounce in a downtrend", "mid", "The long-term trend is down, but it has bounced over the past week."),
    "downtrend": ("Downtrend", "down", "Below its 1-year average and down over 3 months."),
    "sideways": ("Sideways", "mid", "No clear direction across the week, 3 months and year."),
}


def _pct(x: float) -> str:
    return f"{abs(x) * 100:.1f}%"


def _signed(x: float) -> str:
    return f"{'up' if x >= 0 else 'down'} {_pct(x)}"


def classify(df: pd.DataFrame) -> dict:
    """Read one stock's trend across three time frames and name the pattern."""
    c = df["Close"].dropna()
    last = float(c.iloc[-1])
    ret5 = last / float(c.iloc[-6]) - 1 if len(c) > 6 else 0.0
    ret63 = last / float(c.iloc[-64]) - 1 if len(c) > 64 else last / float(c.iloc[0]) - 1
    sma200 = float(c.tail(200).mean()) if len(c) >= 120 else None
    sma50 = float(c.tail(50).mean()) if len(c) >= 50 else None
    long_up = last > sma200 if sma200 else ret63 > 0
    high = float(c.tail(252).max())
    from_high = last / high - 1
    if long_up and from_high > -0.03:
        key = "near_high"
    elif long_up and ret63 > 0.05 and ret5 >= 0:
        key = "strong_up"
    elif long_up and ret5 < -0.02:
        key = "pullback"
    elif not long_up and ret5 > 0.02:
        key = "bounce"
    elif not long_up and ret63 < -0.05:
        key = "downtrend"
    else:
        key = "sideways"
    chg = c.diff().dropna()
    streak, sign = 0, 0
    for v in reversed(chg.tolist()):
        s = 1 if v > 0 else -1 if v < 0 else 0
        if s == 0 or (sign and s != sign):
            break
        sign, streak = s, streak + 1
    rsi = float(predict.rsi(c).iloc[-1])
    cross = None
    if sma50 and sma200:
        gap = sma50 / sma200 - 1
        if abs(gap) < 0.015:
            cross = "above" if gap < 0 and c.tail(50).iloc[-1] > c.tail(50).iloc[0] else "below" if gap > 0 and ret63 < 0 else None
    return {"pattern": key, "ret5": ret5, "ret63": ret63, "from_high": from_high, "streak": streak * sign,
            "rsi": rsi, "cross": cross, "close": last}


def intraday(df: pd.DataFrame | None, prev_close: float | None) -> dict | None:
    """How the latest session is going, from 5-minute bars."""
    if df is None or len(df) < 3 or not prev_close:
        return None
    c = df["Close"].dropna()
    last, first_open = float(c.iloc[-1]), float(df["Open"].iloc[0])
    hour_ago = float(c.iloc[-13]) if len(c) > 13 else float(c.iloc[0])
    return {
        "date": df.index[-1].strftime("%Y-%m-%d"), "time": df.index[-1].strftime("%-I:%M %p"),
        "last": last, "chg": last / prev_close - 1, "since_open": last / first_open - 1,
        "high": float(df["High"].max()), "low": float(df["Low"].min()), "last_hour": last / hour_ago - 1,
    }


def trend_word(score) -> str:
    return "Rising" if score is not None and score >= 2 else "Falling" if score is not None and score <= -2 else "Mixed"


def build(snap: dict, watch: dict, daily: dict, minutes: dict, history: list, names: dict | None = None) -> dict:
    names = names or {}
    etf = snap["etf"]
    pred = etf["prediction"]
    tickers = [i["ticker"] for i in watch.get("items", [])]
    items = {i["ticker"]: i for i in watch.get("items", [])}
    sections = []

    # ---- today's session (intraday) ----
    sess = {}
    for t, df in daily.items():
        if t not in minutes:
            continue
        mdf = minutes[t]
        last_daily = df.index[-1].strftime("%Y-%m-%d")
        mdate = mdf.index[-1].strftime("%Y-%m-%d") if len(mdf) else None
        prev = float(df["Close"].iloc[-1]) if mdate and mdate > last_daily else (float(df["Close"].iloc[-2]) if len(df) > 1 else None)
        r = intraday(mdf, prev)
        if r:
            sess[t] = r
    voo = sess.get(etf["ticker"])
    lines = []
    live = bool(voo) and voo["date"] > etf["quote"]["as_of"]
    if voo:
        when = f"as of {voo['time']} ET" if live else f"on {datetime.strptime(voo['date'], '%Y-%m-%d'):%b %-d}"
        lines.append({"text": f"VOO is {_signed(voo['chg'])} {when} (at ${voo['last']:,.2f}). Today's range: ${voo['low']:,.2f} to ${voo['high']:,.2f}.", "tone": "up" if voo["chg"] >= 0 else "down", "tickers": ["VOO"]})
        lh = voo["last_hour"]
        if abs(lh) >= 0.001:
            lines.append({"text": f"Over the last hour it has been {'climbing' if lh > 0 else 'slipping'} ({_signed(lh)}).", "tone": "up" if lh > 0 else "down", "tickers": []})
    if sess:
        up = [t for t, r in sess.items() if r["chg"] > 0]
        dn = [t for t, r in sess.items() if r["chg"] < 0]
        lines.append({"text": f"{len(up)} of {len(sess)} stocks on the list are up {'so far today' if live else 'in the latest session'}, {len(dn)} are down.", "tone": "up" if len(up) > len(dn) else "down" if len(dn) > len(up) else "mid", "tickers": []})
        ranked = sorted(sess.items(), key=lambda kv: kv[1]["chg"])
        hi, lo = ranked[-1], ranked[0]
        if hi[1]["chg"] > 0:
            lines.append({"text": f"Biggest gain: {hi[0]} {_signed(hi[1]['chg'])}. Biggest drop: {lo[0]} {_signed(lo[1]['chg'])}.", "tone": "mid", "tickers": [hi[0], lo[0]]})
    if lines:
        sections.append({"title": "Today's session" if live else "Latest session", "items": lines})

    # ---- trend patterns ----
    reads = {t: classify(df) for t, df in daily.items() if len(df) >= 30}
    groups: dict[str, list[str]] = {}
    for t in tickers:
        if t in reads:
            groups.setdefault(reads[t]["pattern"], []).append(t)
    pat_items = []
    for key in ("near_high", "strong_up", "pullback", "bounce", "sideways", "downtrend"):
        if groups.get(key):
            label, tone, why = PATTERNS[key]
            pat_items.append({"label": label, "tone": tone, "why": why, "tickers": groups[key]})
    if pat_items:
        sections.append({"title": "Trend patterns", "patterns": pat_items})

    # ---- what changed since the last report (the bot's memory) ----
    today = etf["quote"]["as_of"]
    prior = next((h for h in history if h.get("date", "") < today and h.get("stocks")), None)
    changes = []
    if prior:
        if prior.get("signal") and prior["signal"] != pred["signal"]:
            word = {"BULLISH": "Leaning up", "BEARISH": "Leaning down"}
            changes.append({"text": f"VOO's call changed from {word.get(prior['signal'], 'Mixed signals')} to {word.get(pred['signal'], 'Mixed signals')}.", "tone": "mid", "tickers": ["VOO"]})
        for t in tickers:
            before, now = prior["stocks"].get(t, {}).get("s"), items.get(t, {}).get("trend_score")
            if before is None or now is None:
                continue
            a, b = trend_word(before), trend_word(now)
            if a != b:
                tone = "up" if b == "Rising" or (a == "Falling" and b == "Mixed") else "down"
                changes.append({"text": f"{t} flipped from {a} to {b}.", "tone": tone, "tickers": [t]})
        if not changes:
            changes.append({"text": f"No trend changes since {datetime.strptime(prior['date'], '%Y-%m-%d'):%b %-d}. Every stock kept its reading.", "tone": "mid", "tickers": []})
        sections.append({"title": f"What changed since {datetime.strptime(prior['date'], '%Y-%m-%d'):%b %-d}", "items": changes})

    # ---- streaks, calm vs choppy ----
    mood_lines = []
    v = reads.get(etf["ticker"])
    if v and abs(v["streak"]) >= 2:
        mood_lines.append({"text": f"VOO has closed {'higher' if v['streak'] > 0 else 'lower'} {abs(v['streak'])} days in a row.", "tone": "up" if v["streak"] > 0 else "down", "tickers": ["VOO"]})
    for t in tickers:
        r = reads.get(t)
        if t != etf["ticker"] and r and abs(r["streak"]) >= 4:
            mood_lines.append({"text": f"{t} has closed {'higher' if r['streak'] > 0 else 'lower'} {abs(r['streak'])} days in a row.", "tone": "up" if r["streak"] > 0 else "down", "tickers": [t]})
    vdf = daily.get(etf["ticker"])
    if vdf is not None and len(vdf) > 260:
        rets = vdf["Close"].pct_change().dropna()
        recent, usual = float(rets.tail(20).std()), float(rets.tail(252).std())
        if usual > 0:
            ratio = recent / usual
            word = "calmer than usual" if ratio < 0.8 else "choppier than usual" if ratio > 1.25 else "about as calm as usual"
            mood_lines.append({"text": f"Day-to-day swings in VOO over the past month are {word} for the year.", "tone": "mid", "tickers": []})
    if mood_lines:
        sections.append({"title": "Streaks and mood", "items": mood_lines})

    # ---- what to watch ----
    watch_lines = []
    for t in tickers:
        r = reads.get(t)
        if not r:
            continue
        if r["cross"] == "above":
            watch_lines.append({"text": f"{t}: its 50-day average is about to cross above its 200-day average, often read as a turn up.", "tone": "up", "tickers": [t]})
        elif r["cross"] == "below":
            watch_lines.append({"text": f"{t}: its 50-day average is about to cross below its 200-day average, often read as a turn down.", "tone": "down", "tickers": [t]})
        if r["rsi"] >= 70:
            watch_lines.append({"text": f"{t} rose fast lately (RSI {r['rsi']:.0f}) and could cool off.", "tone": "mid", "tickers": [t]})
        elif r["rsi"] <= 30:
            watch_lines.append({"text": f"{t} fell fast lately (RSI {r['rsi']:.0f}) and could bounce.", "tone": "mid", "tickers": [t]})
    if watch_lines:
        sections.append({"title": "What to watch", "items": watch_lines[:6]})

    # ---- headline ----
    ups = sum(1 for t in tickers if trend_word(items.get(t, {}).get("trend_score")) == "Rising")
    downs = sum(1 for t in tickers if trend_word(items.get(t, {}).get("trend_score")) == "Falling")
    tone = "up" if ups > downs + 2 else "down" if downs > ups + 2 else "mid"
    mood = {"up": "Mostly positive", "down": "Mostly negative", "mid": "Mixed"}[tone]
    bits = [f"{mood} market. {ups} stocks trending up, {downs} trending down"]
    if voo:
        bits.append(f"VOO {_signed(voo['chg'])} {'today' if live else 'in the latest session'}")
    headline = "; ".join(bits) + "."

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": f"{voo['date']} {voo['time']}" if voo else today,
        "live": live,
        "headline": headline,
        "tone": tone,
        "sections": sections,
    }


def memory_entry(run: dict, watch: dict) -> dict:
    """What the bot remembers about a day, so the next report can say what changed."""
    run = dict(run)
    run["stocks"] = {i["ticker"]: {"s": i.get("trend_score"), "c": i.get("close")} for i in watch.get("items", [])}
    return run
