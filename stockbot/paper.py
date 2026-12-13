"""Practice account: pretend money that the bot trades on its own odds, under fixed risk limits.

The rules follow the bot's test results: only the 1-year odds beat a plain "stocks usually go up"
guess out of sample, so the account holds a spread of the strongest 1-year names rather than
trading in and out on short-term calls.

  AI    Claude's sessions read the day's news and give a 1-year probability per stock and a market read
        (risk-on / neutral / risk-off). When a view is under 4 days old, the 1-year odds below are the
        50/50 blend of the model and Claude, with buy/sell lines of 70%/65% instead of 75%/70%;
        on a risk-off read new buys are half size.
  Buy   1-year odds >= 75% and 1-month odds >= 55%, strongest 1-year odds first;
        15% of the account each, up to 10 positions (8 while VOO is below its 200-day average);
        only 3% stays in cash.
        A stock that swings a lot gets a smaller slice, so that hitting its stop-loss costs at most
        1.5% of the account.
  Sell  1-year odds < 70% or 1-month odds < 52%. Stop-loss sized to each stock's normal swings:
        2.5x its average daily range (14-day ATR) under the buy price, never tighter than 6% or wider
        than 20% (10% when there's no range data). Trailing stop 1.5x that width under the highest
        price since buying. A calm stock like BRK-B gets a ~6% stop, a wild one like TSLA ~12%.
  Caps  down 3% on the day: no new buys until tomorrow. After a stop, that stock waits 7 days.
  Hours stocks trade 9:30 AM-4:00 PM Eastern on market days only; Bitcoin around the clock.
  Costs 0.05% per trade for slippage. Fractional shares.

The benchmark is the same starting cash put into VOO on day one and held.
Nothing here touches a brokerage: every trade is simulated.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
START_CASH = 100_000.0
RULES = {
    "buy_year": 0.75, "buy_month": 0.55, "sell_year": 0.70, "sell_month": 0.52,
    "size": 0.15, "max_pos": 10, "max_pos_weak": 8, "cash_floor": 0.03,
    "stop_atr": 2.5, "stop_min": 0.06, "stop_max": 0.20, "stop_default": 0.10, "trail_x": 1.5,
    "risk": 0.015, "ai_weight": 0.5, "ai_days": 4, "buy_blend": 0.70, "sell_blend": 0.65, "risk_off_size": 0.5, "day_cap": 0.03, "bench_days": 7, "slip": 0.0005,
}
CRYPTO = {"BTC-USD"}
BENCH = "VOO"


def stocks_trading(now: datetime) -> bool:
    """Regular US session: weekdays 9:30 AM to 4:00 PM Eastern."""
    m = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 30 <= m < 16 * 60


def quotes(watch: dict, minute: dict | None) -> dict:
    """Freshest price per ticker: {t: (price, 'YYYY-MM-DD', 'HH:MM' or '')}."""
    out = {}
    for it in (watch or {}).get("items", []):
        if it.get("close"):
            out[it["ticker"]] = (float(it["close"]), it.get("as_of", ""), "")
    for t, m in ((minute or {}).get("items") or {}).items():
        if m.get("t") and m.get("c"):
            day, _, hm = m["t"][-1].partition(" ")
            if t not in out or day >= out[t][1]:
                out[t] = (float(m["c"][-1]), day, hm)
    return out


def odds(analysis: dict) -> dict:
    """{t: (1-year p, 1-month p)} from the bot's ML forecasts."""
    res = {}
    for t, s in ((analysis or {}).get("stocks") or {}).items():
        ml = s.get("ml") or {}
        if ml.get("year") and ml.get("month"):
            res[t] = (float(ml["year"]["p"]), float(ml["month"]["p"]))
    return res


def atr_pct(watch: dict, n: int = 14) -> dict:
    """{t: average true range over the last n days as a fraction of the last close}."""
    res = {}
    for it in (watch or {}).get("items", []):
        h, l, c = it.get("h") or [], it.get("l") or [], it.get("c") or []
        if min(len(h), len(l), len(c)) <= n or not c[-1]:
            continue
        try:
            tr = [max(h[k] - l[k], abs(h[k] - c[k - 1]), abs(l[k] - c[k - 1])) for k in range(len(c) - n, len(c))]
        except TypeError:  # a missing bar
            continue
        res[it["ticker"]] = sum(tr) / n / c[-1]
    return res


def stop_width(t: str, vol: dict | None) -> float:
    """How far under the buy price the stop-loss sits for this stock."""
    R, a = RULES, (vol or {}).get(t)
    if not a or a <= 0:
        return R["stop_default"]
    return round(min(R["stop_max"], max(R["stop_min"], R["stop_atr"] * a)), 4)


def stop_price(p: dict) -> float:
    """The higher of the stop-loss under the cost and the trailing stop under the peak."""
    w = p.get("stop_w", RULES["stop_default"])
    return max(p["cost"] * (1 - w), p.get("peak", p["cost"]) * (1 - min(0.30, RULES["trail_x"] * w)))


def above_200(watch: dict, px: float | None) -> bool:
    it = next((i for i in (watch or {}).get("items", []) if i["ticker"] == BENCH), None)
    if not it or len(it.get("c", [])) < 200 or px is None:
        return True
    return px >= sum(it["c"][-200:]) / 200


def _r(x, n=2):
    return round(float(x), n)


def ai_views(claude: dict | None, now: datetime) -> tuple[dict, str | None]:
    """Claude's fresh 1-year views {t: p} and market regime from its account file (empty when stale)."""
    cut = (now.astimezone(ET) - timedelta(days=RULES["ai_days"])).strftime("%Y-%m-%d")
    c = claude or {}
    views = {t: float(v["y"]) for t, v in (c.get("views") or {}).items() if v.get("d", "") >= cut and v.get("y") is not None}
    mk = c.get("market") or {}
    return views, (mk.get("regime") if mk.get("d", "") >= cut else None)


def step(state: dict | None, q: dict, od: dict, now: datetime, strong_market: bool = True,
         vol: dict | None = None, ai: dict | None = None, regime: str | None = None) -> dict | None:
    """Advance the account one run: mark to market, sell, buy, record. Returns the new state."""
    now = now.astimezone(ET)
    today = now.strftime("%Y-%m-%d")
    stamp = now.strftime("%Y-%m-%d %H:%M")
    R = RULES

    def tradable(t):
        if t not in q:
            return False
        if t in CRYPTO:
            return True
        return stocks_trading(now) and q[t][1] == today  # no stale prices, no holidays

    ai = ai or {}

    def year(t):  # 1-year odds: the model's, blended 50/50 with Claude's news-based view when there is one
        if t in ai:
            return (1 - R["ai_weight"]) * od[t][0] + R["ai_weight"] * ai[t]
        return od[t][0]

    def buy_line(t):
        return R["buy_blend"] if t in ai else R["buy_year"]

    def sell_line(t):
        return R["sell_blend"] if t in ai else R["sell_year"]

    if state is None:
        if BENCH not in q or not tradable(BENCH):
            return None  # open the account on a live market day so the benchmark starts fairly
        px = q[BENCH][0]
        state = {"start": today, "cash0": START_CASH, "cash": START_CASH, "positions": {},
                 "bench": {"t": BENCH, "qty": START_CASH / (px * (1 + R["slip"])), "px": px},
                 "day": {"date": today, "start": START_CASH}, "benched": {}, "trades": [],
                 "equity": [], "intraday": [], "rules": R}
    state["rules"] = R
    P = state["positions"]
    for t, p in P.items():
        p.setdefault("stop_w", stop_width(t, vol))  # positions bought under the old flat 10% rule
        if t in q:
            p["px"] = q[t][0]
            if tradable(t):
                p["peak"] = max(p.get("peak", p["cost"]), q[t][0])
        p["stop_px"] = _r(stop_price(p), 4)
    if BENCH in q:
        state["bench"]["px"] = q[BENCH][0]

    def equity():
        return state["cash"] + sum(p["qty"] * p["px"] for p in P.values())

    if state["day"]["date"] != today:
        state["day"] = {"date": today, "start": _r(equity())}
        state["intraday"] = []
    state["benched"] = {t: d for t, d in state["benched"].items() if d > today}

    def trade(t, side, qty, px, why, pl=None):
        rec = {"at": stamp, "t": t, "side": side, "qty": round(qty, 6), "px": _r(px, 4),
               "value": _r(qty * px), "why": why}
        if pl is not None:
            rec["pl"] = _r(pl)
            rec["plp"] = round(pl / (qty * P[t]["cost"]), 4) if t in P else None
        state["trades"].insert(0, rec)
        del state["trades"][300:]

    # sells
    for t in list(P):
        if not tradable(t):
            continue
        p, px = P[t], q[t][0]
        why = None
        if px <= stop_price(p):
            why = "stop" if px < p["cost"] else "trail"
        elif t in od and (year(t) < sell_line(t) or od[t][1] < R["sell_month"]):
            why = "odds"
        if why:
            fill = px * (1 - R["slip"])
            pl = p["qty"] * (fill - p["cost"])
            trade(t, "sell", p["qty"], fill, why, pl)
            state["cash"] += p["qty"] * fill
            del P[t]
            if why in ("stop", "trail"):
                until = (now + timedelta(days=R["bench_days"])).strftime("%Y-%m-%d")
                state["benched"][t] = until

    # buys
    eq = equity()
    capped = eq < state["day"]["start"] * (1 - R["day_cap"])
    state["capped"] = capped
    limit = R["max_pos"] if strong_market else R["max_pos_weak"]
    if not capped:
        picks = sorted((t for t, (y, m) in od.items()
                        if year(t) >= buy_line(t) and m >= R["buy_month"] and t not in P
                        and t not in state["benched"] and tradable(t)),
                       key=lambda t: (-year(t), -od[t][1], t))
        size = R["size"] * (R["risk_off_size"] if regime == "risk_off" else 1)
        for t in picks:
            if len(P) >= limit:
                break
            w = stop_width(t, vol)
            spend = min(size * eq, R["risk"] * eq / w, state["cash"] - R["cash_floor"] * eq)
            if spend < 0.02 * eq:
                break
            fill = q[t][0] * (1 + R["slip"])
            qty = spend / fill
            state["cash"] -= qty * fill
            P[t] = {"qty": qty, "cost": fill, "px": q[t][0], "peak": q[t][0], "since": today, "stop_w": w}
            P[t]["stop_px"] = _r(stop_price(P[t]), 4)
            ai_txt = f" · Claude 1Y {ai[t]:.0%} → {year(t):.0%}" if t in ai else ""
            trade(t, "buy", qty, fill, f"1Y {od[t][0]:.0%}{ai_txt} · 1M {od[t][1]:.0%}")

    return _record(state, now, {"strong_market": strong_market, "ai_views": len(ai), "regime": regime})


def _record(state: dict, now: datetime, extra: dict) -> dict:
    """Mark the account's equity for today and the intraday line, and refresh its stats."""
    P = state["positions"]
    today, stamp = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d %H:%M")
    eq = state["cash"] + sum(p["qty"] * p["px"] for p in P.values())
    b = state["bench"]["qty"] * state["bench"]["px"]
    if state["equity"] and state["equity"][-1]["d"] == today:
        state["equity"][-1].update(e=_r(eq), b=_r(b))
    else:
        state["equity"].append({"d": today, "e": _r(eq), "b": _r(b)})
    hm = now.strftime("%H:%M")
    if not state["intraday"] or state["intraday"][-1][0] != hm:
        state["intraday"].append([hm, _r(eq), _r(b)])
    peak, mdd = 0.0, 0.0
    for r in state["equity"]:
        peak = max(peak, r["e"])
        mdd = min(mdd, r["e"] / peak - 1)
    closed = [x for x in state["trades"] if x["side"] == "sell"]
    state["stats"] = {
        "equity": _r(eq), "ret": round(eq / state["cash0"] - 1, 4), "bench_ret": round(b / state["cash0"] - 1, 4),
        "day_ret": round(eq / state["day"]["start"] - 1, 4), "max_dd": round(mdd, 4),
        "cash_pct": round(state["cash"] / eq, 4), "n_pos": len(P), "n_trades": len(state["trades"]),
        "closed": len(closed), "wins": sum(1 for x in closed if x.get("pl", 0) > 0), **extra,
    }
    state["cash"] = _r(state["cash"], 4)
    state["updated_at"] = stamp
    return state


MOMENTUM = {"top": 5, "slip": 0.0005, "lookback": 252, "skip": 21}


def momentum_scores(watch: dict) -> dict:
    """Past-year return skipping the latest month, from the watchlist's daily closes (the lab's momentum rule)."""
    M, res = MOMENTUM, {}
    for it in (watch or {}).get("items", []):
        c = it.get("c") or []
        if len(c) > M["lookback"] and c[-1 - M["lookback"]] and c[-1 - M["skip"]]:
            res[it["ticker"]] = c[-1 - M["skip"]] / c[-1 - M["lookback"]] - 1
    return res


def step_momentum(state: dict | None, q: dict, scores: dict, now: datetime, vol: dict | None = None) -> dict | None:
    """Second practice account: hold the 5 strongest past-year stocks, swapping them once a month.

    Rebalances on its first run while the stock market is open in each new month: sells what fell out
    of the top 5 and splits the money evenly into the newcomers. Between rebalances it holds, except
    that each position has the same stop-losses as the bot's account (stop_width / stop_price: 2.5x
    the stock's daily range under the cost, 6-20%, trailing 1.5x that under the peak). A stopped
    stock waits 7 days, and its cash goes straight into the next-strongest stock not already held.
    """
    now = now.astimezone(ET)
    today, stamp, month = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d %H:%M"), now.strftime("%Y-%m")
    M = MOMENTUM
    live = stocks_trading(now) and BENCH in q and q[BENCH][1] == today
    if state is None:
        if not live:
            return None
        px = q[BENCH][0]
        state = {"start": today, "cash0": START_CASH, "cash": START_CASH, "positions": {},
                 "bench": {"t": BENCH, "qty": START_CASH / (px * (1 + M["slip"])), "px": px},
                 "day": {"date": today, "start": START_CASH}, "trades": [], "equity": [], "intraday": [],
                 "rules": M, "month": ""}
    P = state["positions"]
    state.setdefault("benched", {})
    state["benched"] = {t: d for t, d in state["benched"].items() if d > today}

    def tradable(t):
        return t in q and (t in CRYPTO or (stocks_trading(now) and q[t][1] == today))

    for t, p in P.items():
        p.setdefault("stop_w", stop_width(t, vol))  # positions bought before stops existed
        if t in q:
            p["px"] = q[t][0]
            if tradable(t):
                p["peak"] = max(p.get("peak", p["cost"]), q[t][0])
        p["stop_px"] = _r(stop_price(p), 4)
    if BENCH in q:
        state["bench"]["px"] = q[BENCH][0]
    eq = state["cash"] + sum(p["qty"] * p["px"] for p in P.values())
    if state["day"]["date"] != today:
        state["day"] = {"date": today, "start": round(eq, 2)}
        state["intraday"] = []

    def trade(t, side, qty, px, why, pl=None):
        rec = {"at": stamp, "t": t, "side": side, "qty": round(qty, 6), "px": _r(px, 4), "value": _r(qty * px), "why": why}
        if pl is not None:
            rec["pl"] = _r(pl)
        state["trades"].insert(0, rec)
        del state["trades"][300:]

    for t in list(P):  # stop-losses, checked every run the price can trade
        p = P[t]
        if tradable(t) and q[t][0] <= stop_price(p):
            fill = q[t][0] * (1 - M["slip"])
            trade(t, "sell", p["qty"], fill, "stop" if fill < p["cost"] else "trail", p["qty"] * (fill - p["cost"]))
            state["cash"] += p["qty"] * fill
            del P[t]
            state["benched"][t] = (now + timedelta(days=RULES["bench_days"])).strftime("%Y-%m-%d")

    ranked = sorted((t for t in scores if t in q and t not in state["benched"] and (t in CRYPTO or q[t][1] == today)),
                    key=lambda t: (-scores[t], t))
    if live and state.get("month") != month and len(ranked) >= M["top"]:
        top = ranked[:M["top"]]
        for t in [t for t in P if t not in top]:
            p, fill = P[t], q[t][0] * (1 - M["slip"])
            trade(t, "sell", p["qty"], fill, "left the top 5", p["qty"] * (fill - p["cost"]))
            state["cash"] += p["qty"] * fill
            del P[t]
        new = [t for t in top if t not in P]
        eq = state["cash"] + sum(p["qty"] * p["px"] for p in P.values())
        for i, t in enumerate(new):
            spend = min(eq / M["top"], state["cash"] / (len(new) - i))
            fill = q[t][0] * (1 + M["slip"])
            qty = spend / fill
            state["cash"] -= qty * fill
            P[t] = {"qty": qty, "cost": fill, "px": q[t][0], "peak": q[t][0], "since": today, "stop_w": stop_width(t, vol)}
            P[t]["stop_px"] = _r(stop_price(P[t]), 4)
            trade(t, "buy", qty, fill, f"#{top.index(t) + 1} · past year {scores[t]:+.0%}")
        state["month"] = month
        state["picks"] = [{"t": t, "score": round(scores[t], 4)} for t in top]
    elif live and state.get("month") == month and len(P) < M["top"] and state["cash"] > 0.02 * eq:
        # a stop freed a slot mid-month: put the cash to work in the next-strongest name right away
        new = [t for t in ranked if t not in P][:M["top"] - len(P)]
        for i, t in enumerate(new):
            spend = state["cash"] / (len(new) - i)
            fill = q[t][0] * (1 + M["slip"])
            qty = spend / fill
            state["cash"] -= qty * fill
            P[t] = {"qty": qty, "cost": fill, "px": q[t][0], "peak": q[t][0], "since": today, "stop_w": stop_width(t, vol)}
            P[t]["stop_px"] = _r(stop_price(P[t]), 4)
            trade(t, "buy", qty, fill, f"replaces a stop · #{ranked.index(t) + 1} · past year {scores[t]:+.0%}")
    state["next"] = "first market day of next month" if state.get("month") == month else "next market-hours run"
    state = _record(state, now, {})
    state["updated_at"] = stamp
    return state


def run(prev_path: Path, out: Path, watch: dict, minute: dict | None, analysis: dict, now: datetime | None = None):
    """Load the last state, advance it with the current data, and write paper.json to `out`."""
    try:
        state = json.loads(Path(prev_path).read_text())
    except (OSError, ValueError):
        state = None
    q = quotes(watch, minute)
    now = now or datetime.now(ET)
    try:
        claude = json.loads((Path(prev_path).parent / "paper_claude.json").read_text())
    except (OSError, ValueError):
        claude = None
    ai, regime = ai_views(claude, now)
    new = step(state, q, odds(analysis), now, above_200(watch, q.get(BENCH, (None,))[0]), atr_pct(watch), ai, regime)
    if new is not None:
        (out / "paper.json").write_text(json.dumps(new, separators=(",", ":")))
    # the momentum account, kept next to the bot's account
    mprev = Path(prev_path).parent / "paper_momentum.json"
    try:
        mstate = json.loads(mprev.read_text())
    except (OSError, ValueError):
        mstate = None
    mom = step_momentum(mstate, q, momentum_scores(watch), now, atr_pct(watch))
    if mom is not None:
        (out / "paper_momentum.json").write_text(json.dumps(mom, separators=(",", ":")))
    elif mstate is not None and mprev.resolve() != (out / "paper_momentum.json").resolve():
        (out / "paper_momentum.json").write_text(json.dumps(mstate, separators=(",", ":")))
    # Claude's account: fills the decisions Claude sessions leave in pilot/inbox/ and grades its forecasts
    from stockbot import pilot

    model_ret = ((new or state or {}).get("stats") or {}).get("ret")
    pilot.run(Path(prev_path).parent / "paper_claude.json", out, q, analysis, watch, now, model_ret)
    return new
