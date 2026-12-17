"""The bot's status report: a plain-English read of the market, written from the data.

Every sentence comes from a measured fact (prices, averages, streaks, changes since the
last report). Nothing is invented; when there is nothing notable to say, a section is left out.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from stockbot import predict

PATTERNS = {
    "near_high": ("Near its 1-year high", "up", "Trading within 3% of its highest price of the past year."),
    "strong_up": ("Strong uptrend", "up", "Above its 200-day average, up over 3 months, and still rising this week."),
    "pullback": ("Pullback in an uptrend", "mid", "The long-term trend is up, but it has dipped over the past week."),
    "bounce": ("Bounce in a downtrend", "mid", "The long-term trend is down, but it has bounced over the past week."),
    "downtrend": ("Downtrend", "down", "Below its 200-day average and down over 3 months."),
    "sideways": ("Sideways", "mid", "No clear direction across the 1-week, 3-month and 1-year horizons."),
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


def build(snap: dict, watch: dict, daily: dict, minutes: dict, history: list, names: dict | None = None,
          sp500: dict | None = None) -> dict:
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
            lines.append({"text": f"Over the last hour it is {'higher' if lh > 0 else 'lower'} ({_signed(lh)}).", "tone": "up" if lh > 0 else "down", "tickers": []})
    if sess:
        up = [t for t, r in sess.items() if r["chg"] > 0]
        dn = [t for t, r in sess.items() if r["chg"] < 0]
        lines.append({"text": f"{len(up)} of {len(sess)} symbols on the watchlist are up {'so far today' if live else 'in the latest session'}, {len(dn)} are down.", "tone": "up" if len(up) > len(dn) else "down" if len(dn) > len(up) else "mid", "tickers": []})
        ranked = sorted(sess.items(), key=lambda kv: kv[1]["chg"])
        hi, lo = ranked[-1], ranked[0]
        if hi[1]["chg"] > 0:
            lines.append({"text": f"Biggest gain: {hi[0]} {_signed(hi[1]['chg'])}. Biggest drop: {lo[0]} {_signed(lo[1]['chg'])}.", "tone": "mid", "tickers": [hi[0], lo[0]]})
    if lines:
        sections.append({"title": "Today's session" if live else "Latest session", "items": lines})

    # ---- S&P 500 analysis ----
    if sp500:
        sections.append({"title": "S&P 500 analysis", "items": sp500["lines"] + [{"text": sp500["summary"], "tone": sp500["tone"]}]})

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
            word = {"BULLISH": "Bullish", "BEARISH": "Bearish"}
            changes.append({"text": f"VOO's signal changed from {word.get(prior['signal'], 'Neutral')} to {word.get(pred['signal'], 'Neutral')}.", "tone": "mid", "tickers": ["VOO"]})
        for t in tickers:
            before, now = prior["stocks"].get(t, {}).get("s"), items.get(t, {}).get("trend_score")
            if before is None or now is None:
                continue
            a, b = trend_word(before), trend_word(now)
            if a != b:
                tone = "up" if b == "Rising" or (a == "Falling" and b == "Mixed") else "down"
                changes.append({"text": f"{t} flipped from {a} to {b}.", "tone": tone, "tickers": [t]})
        if not changes:
            changes.append({"text": f"No trend changes since {datetime.strptime(prior['date'], '%Y-%m-%d'):%b %-d}. All symbols held their readings.", "tone": "mid", "tickers": []})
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
        sections.append({"title": "Streaks and volatility", "items": mood_lines})

    # ---- what to watch ----
    watch_lines = []
    for t in tickers:
        r = reads.get(t)
        if not r:
            continue
        if r["cross"] == "above":
            watch_lines.append({"text": f"{t} is approaching a golden cross (50-day average nearing a cross above the 200-day).", "tone": "up", "tickers": [t]})
        elif r["cross"] == "below":
            watch_lines.append({"text": f"{t} is approaching a death cross (50-day average nearing a cross below the 200-day).", "tone": "down", "tickers": [t]})
        if r["rsi"] >= 70:
            watch_lines.append({"text": f"{t} is overbought (RSI {r['rsi']:.0f}); pullbacks are common from these levels.", "tone": "mid", "tickers": [t]})
        elif r["rsi"] <= 30:
            watch_lines.append({"text": f"{t} is oversold (RSI {r['rsi']:.0f}); rebounds are common from these levels.", "tone": "mid", "tickers": [t]})
    if watch_lines:
        sections.append({"title": "What to watch", "items": watch_lines[:6]})

    # ---- headline ----
    ups = sum(1 for t in tickers if trend_word(items.get(t, {}).get("trend_score")) == "Rising")
    downs = sum(1 for t in tickers if trend_word(items.get(t, {}).get("trend_score")) == "Falling")
    tone = "up" if ups > downs + 2 else "down" if downs > ups + 2 else "mid"
    # trends (weeks to months) and today's move are different things: say which is which, and "but" when they disagree
    mood = {"up": "Trends mostly up", "down": "Trends mostly down", "mid": "Mixed trends"}[tone]
    headline = f"{mood}: {ups} stocks rising, {downs} falling"
    if voo:
        against = (tone == "down" and voo["chg"] > 0) or (tone == "up" and voo["chg"] < 0)
        headline += f"{', but' if against else ';'} VOO {_signed(voo['chg'])} {'today' if live else 'in the latest session'}"
    headline += "."

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": f"{voo['date']} {voo['time']}" if voo else today,
        "live": live,
        "headline": headline,
        "tone": tone,
        "sections": sections,
        "sp500": sp500,
    }


def memory_entry(run: dict, watch: dict) -> dict:
    """What the bot remembers about a day, so the next report can say what changed."""
    run = dict(run)
    run["stocks"] = {i["ticker"]: {"s": i.get("trend_score"), "c": i.get("close")} for i in watch.get("items", [])}
    return run


# ---------------------------------------------------------------- S&P 500 analysis
SECTORS = {
    "XLK": "Technology", "XLC": "Communication", "XLY": "Consumer discretionary", "XLF": "Financials",
    "XLV": "Health care", "XLI": "Industrials", "XLE": "Energy", "XLB": "Materials",
    "XLP": "Consumer staples", "XLU": "Utilities", "XLRE": "Real estate",
}
GROWTH, DEFENSIVE = ("XLK", "XLY", "XLC"), ("XLP", "XLU", "XLV")


def _ret(c: pd.Series, n: int) -> float | None:
    c = c.dropna()
    return float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else None


def sp500_analysis(gspc: pd.DataFrame, vix: pd.DataFrame | None = None, rsp: pd.DataFrame | None = None,
                   spy: pd.DataFrame | None = None, sectors: dict | None = None) -> dict:
    """Read the S&P 500 index: returns, trend, distance from its high, fear gauge, breadth and sectors."""
    c = gspc["Close"].dropna()
    last, idx = float(c.iloc[-1]), c.index
    ytd_base = c[c.index.year < idx[-1].year]
    out = {
        "level": last, "as_of": idx[-1].strftime("%Y-%m-%d"),
        "returns": {"day": _ret(c, 1), "week": _ret(c, 5), "month": _ret(c, 21), "3 months": _ret(c, 63),
                    "year to date": float(last / ytd_base.iloc[-1] - 1) if len(ytd_base) else None, "1 year": _ret(c, 252)},
    }
    ath = float(c.max()); out["ath"] = ath; out["ath_date"] = c.idxmax().strftime("%Y-%m-%d"); out["from_ath"] = last / ath - 1
    sma50, sma200 = float(c.tail(50).mean()), float(c.tail(200).mean())
    out["above50"], out["above200"] = last > sma50, last > sma200
    lines = []
    r = out["returns"]
    trend = ("in a healthy uptrend" if out["above50"] and out["above200"] else
             "above its long-term trend but below its 50-day average, a short-term pullback" if out["above200"] else
             "below its 200-day average, a weak long-term trend" if not out["above50"] else
             "bouncing back above its 50-day average but still below its long-term trend")
    lines.append({"text": f"The S&P 500 is at {last:,.0f}, {trend}.", "tone": "up" if out["above200"] else "down"})
    if out["from_ath"] > -0.01:
        lines.append({"text": f"It is at or within 1% of its all-time high ({ath:,.0f}).", "tone": "up"})
    else:
        lines.append({"text": f"It is {_pct(out['from_ath'])} below its all-time high of {ath:,.0f} from {datetime.strptime(out['ath_date'], '%Y-%m-%d'):%b %-d, %Y}.",
                      "tone": "down" if out["from_ath"] < -0.1 else "mid"})
    parts = [f"{k} {'+' if v >= 0 else '−'}{abs(v) * 100:.1f}%" for k, v in r.items() if v is not None and k != "day"]
    if parts:
        lines.append({"text": "Performance: " + ", ".join(parts) + ".", "tone": "mid"})
    # fear gauge
    if vix is not None and len(vix) > 6:
        v = vix["Close"].dropna(); lv, wk = float(v.iloc[-1]), float(v.iloc[-6])
        zone = "calm" if lv < 15 else "normal" if lv < 20 else "elevated" if lv < 30 else "high"
        out["vix"] = {"level": lv, "week_ago": wk, "zone": zone}
        drift = "rising" if lv > wk * 1.1 else "easing" if lv < wk * 0.9 else "steady"
        lines.append({"text": f"The VIX is {lv:.1f} ({zone}) and {drift} versus a week ago.",
                      "tone": "up" if zone in ("calm", "normal") and drift != "rising" else "down" if zone == "high" or drift == "rising" else "mid"})
    # breadth: equal-weight vs the usual cap-weighted index
    if rsp is not None and spy is not None:
        a, b = _ret(rsp["Close"], 21), _ret(spy["Close"], 21)
        if a is not None and b is not None:
            gap = a - b; out["breadth_gap"] = gap
            if gap < -0.01:
                txt = f"The rally is narrow: the average S&P stock ({'+' if a >= 0 else '−'}{abs(a) * 100:.1f}%) trailed the index ({'+' if b >= 0 else '−'}{abs(b) * 100:.1f}%) over the month, so leadership is concentrated in the largest names."
            elif gap > 0.01:
                txt = f"The move is broad: the average S&P stock ({'+' if a >= 0 else '−'}{abs(a) * 100:.1f}%) beat the index ({'+' if b >= 0 else '−'}{abs(b) * 100:.1f}%) over the month."
            else:
                txt = "The average S&P stock moved in line with the index over the month, so the move is fairly even."
            lines.append({"text": txt, "tone": "down" if gap < -0.01 else "up" if gap > 0.01 else "mid"})
    # sector rotation
    if sectors:
        ranked = sorted(((t, _ret(df["Close"], 21)) for t, df in sectors.items()), key=lambda kv: (kv[1] is None, -(kv[1] or 0)))
        ranked = [(t, v) for t, v in ranked if v is not None]
        out["sectors"] = [{"t": t, "name": SECTORS.get(t, t), "month": v} for t, v in ranked]
        if len(ranked) >= 4:
            lead = ", ".join(f"{SECTORS[t]} ({'+' if v >= 0 else '−'}{abs(v) * 100:.1f}%)" for t, v in ranked[:2])
            lag = ", ".join(f"{SECTORS[t]} ({'+' if v >= 0 else '−'}{abs(v) * 100:.1f}%)" for t, v in ranked[-2:])
            lines.append({"text": f"Leading sectors this month: {lead}. Lagging: {lag}.", "tone": "mid"})
            g = [v for t, v in ranked if t in GROWTH]; d = [v for t, v in ranked if t in DEFENSIVE]
            if g and d:
                gm, dm = sum(g) / len(g), sum(d) / len(d)
                lines.append({"text": "On average, growth sectors (tech, communication, consumer discretionary) are beating defensive ones (staples, utilities, health care): a risk-on lean." if gm > dm + 0.01 else
                              "On average, defensive sectors (staples, utilities, health care) are beating growth ones (tech, communication, consumer discretionary): a risk-off lean." if dm > gm + 0.01 else
                              "Growth and defensive sectors are moving about the same.",
                              "tone": "up" if gm > dm + 0.01 else "down" if dm > gm + 0.01 else "mid"})
    score = (1 if out["above50"] else -1) + (1 if out["above200"] else -1) + (1 if (r.get("month") or 0) > 0 else -1)
    score += (1 if out.get("vix", {}).get("zone") in ("calm", "normal") else -1) if "vix" in out else 0
    out["tone"] = "up" if score >= 2 else "down" if score <= -2 else "mid"
    out["summary"] = {"up": "Overall, the S&P 500's backdrop looks constructive.",
                      "down": "Overall, the S&P 500's backdrop looks weak; caution is warranted.",
                      "mid": "Overall, the S&P 500 is giving mixed signals."}[out["tone"]]
    out["lines"] = lines
    return out


def archive(reports: list, report: dict, keep: int = 90) -> list:
    """Keep one report per market day (the latest run of that day wins), newest first."""
    day = report["as_of"][:10]
    entry = {**report, "day": day}
    kept = [r for r in reports if r.get("day") != day] + [entry]
    kept.sort(key=lambda r: r["day"], reverse=True)
    return kept[:keep]
