"""Practice account: pretend money that the bot trades on its own odds, under fixed risk limits.

The rules follow the bot's test results: only the 1-year odds beat a plain "stocks usually go up"
guess out of sample, so the account holds a spread of the strongest 1-year names rather than
trading in and out on short-term calls.

  Buy   1-year odds >= 75% and 1-month odds >= 55%, strongest 1-year odds first;
        11% of the account each, up to 8 positions (4 while VOO is below its 200-day average);
        at least 12% always stays in cash.
  Sell  1-year odds < 70% or 1-month odds < 52%; stop-loss 10% under the buy price;
        trailing stop 15% under the highest price since buying.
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
    "size": 0.11, "max_pos": 8, "max_pos_weak": 4, "cash_floor": 0.12,
    "stop": 0.10, "trail": 0.15, "day_cap": 0.03, "bench_days": 7, "slip": 0.0005,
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


def above_200(watch: dict, px: float | None) -> bool:
    it = next((i for i in (watch or {}).get("items", []) if i["ticker"] == BENCH), None)
    if not it or len(it.get("c", [])) < 200 or px is None:
        return True
    return px >= sum(it["c"][-200:]) / 200


def _r(x, n=2):
    return round(float(x), n)


def step(state: dict | None, q: dict, od: dict, now: datetime, strong_market: bool = True) -> dict | None:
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

    if state is None:
        if BENCH not in q or not tradable(BENCH):
            return None  # open the account on a live market day so the benchmark starts fairly
        px = q[BENCH][0]
        state = {"start": today, "cash0": START_CASH, "cash": START_CASH, "positions": {},
                 "bench": {"t": BENCH, "qty": START_CASH / (px * (1 + R["slip"])), "px": px},
                 "day": {"date": today, "start": START_CASH}, "benched": {}, "trades": [],
                 "equity": [], "intraday": [], "rules": R}
    P = state["positions"]
    for t, p in P.items():
        if t in q:
            p["px"] = q[t][0]
            if tradable(t):
                p["peak"] = max(p.get("peak", p["cost"]), q[t][0])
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
        if px <= p["cost"] * (1 - R["stop"]):
            why = "stop"
        elif px <= p["peak"] * (1 - R["trail"]):
            why = "trail"
        elif t in od and (od[t][0] < R["sell_year"] or od[t][1] < R["sell_month"]):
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
                        if y >= R["buy_year"] and m >= R["buy_month"] and t not in P
                        and t not in state["benched"] and tradable(t)),
                       key=lambda t: (-od[t][0], -od[t][1], t))
        for t in picks:
            if len(P) >= limit:
                break
            spend = min(R["size"] * eq, state["cash"] - R["cash_floor"] * eq)
            if spend < 0.02 * eq:
                break
            fill = q[t][0] * (1 + R["slip"])
            qty = spend / fill
            state["cash"] -= qty * fill
            P[t] = {"qty": qty, "cost": fill, "px": q[t][0], "peak": q[t][0], "since": today}
            trade(t, "buy", qty, fill, f"1Y {od[t][0]:.0%} · 1M {od[t][1]:.0%}")

    # record
    eq = equity()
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
        "closed": len(closed), "wins": sum(1 for x in closed if x.get("pl", 0) > 0),
        "strong_market": strong_market,
    }
    state["cash"] = _r(state["cash"], 4)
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
    new = step(state, q, odds(analysis), now, above_200(watch, q.get(BENCH, (None,))[0]))
    if new is not None:
        (out / "paper.json").write_text(json.dumps(new, separators=(",", ":")))
    return new
