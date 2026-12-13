"""Claude's paper account: a scheduled Claude session decides, the bot fills, and both learn from the results.

The loop
  1. A Claude session runs `python -m stockbot pilot brief`: account, positions and their theses, the
     model's probabilities for every symbol, the market brief, forecast scorecard and its own lessons.
  2. It reviews trades that closed since its last session and graded forecasts, and writes what it
     learned into pilot/lessons.md (in-context learning: every later session reads those lessons).
  3. It writes one decision file to pilot/inbox/ (orders with a thesis and a probability, plus
     1-week and 1-month probability forecasts for the symbols it has a view on), checks it with
     `python -m stockbot pilot check FILE`, pushes it, and starts a bot run.
  4. Every bot run (paper.run) fills new orders at the current price under the hard limits below,
     enforces the stop-losses and the daily loss limit, and grades forecasts whose horizon has
     passed, next to the model's own forecast for the same symbol and day.

The bot is the only writer of the account file and Claude only adds files under pilot/, so the two
never edit the same file. Every trade is simulated; nothing here touches a brokerage.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from stockbot import paper

ET = paper.ET
ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "pilot"
INBOX = PILOT / "inbox"
LESSONS = PILOT / "lessons.md"
START_CASH = paper.START_CASH
BENCH = paper.BENCH
LIMITS = {
    "max_pos": 10,         # positions at once
    "max_size": 0.15,      # of equity in one symbol
    "cash_floor": 0.05,    # always kept in cash
    "default_stop": 0.08,  # stop-loss when the order names none
    "max_stop": 0.15,      # the widest stop allowed
    "day_cap": 0.03,       # down this much on the day: no new buys until tomorrow
    "max_drift": 0.03,     # skip a buy if the price ran up more than this since the decision
    "ttl_hours": 6,        # an order that can't fill within this long expires
    "slip": 0.0005,        # cost per trade
}
HORIZONS = {"w": 5, "m": 21}  # forecast horizons in trading sessions
REGIMES = ("risk_on", "neutral", "risk_off")  # the daily market read
ML_KEY = {"w": "week", "m": "month"}
BUCKETS = ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01))


def _r(x, n=2):
    return round(float(x), n)


def model_odds(analysis: dict) -> dict:
    """{t: {'w': p, 'm': p, 'y': p}} from the bot's ML forecasts."""
    out = {}
    for t, s in ((analysis or {}).get("stocks") or {}).items():
        ml = s.get("ml") or {}
        out[t] = {k: float(ml[v]["p"]) for k, v in (("w", "week"), ("m", "month"), ("y", "year")) if ml.get(v)}
    return out


def read_inbox(inbox: Path = INBOX) -> list[tuple[str, dict]]:
    """Decision files, oldest first: [(file id, document)]. Unreadable files come back as {'error': ...}."""
    res = []
    for f in sorted(Path(inbox).glob("*.json")) if Path(inbox).exists() else []:
        try:
            doc = json.loads(f.read_text())
            if not isinstance(doc, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as exc:
            doc = {"error": str(exc)[:120]}
        res.append((f.stem, doc))
    return res


def read_lessons(path: Path = LESSONS) -> dict:
    """The rules and trade reviews from pilot/lessons.md, for the app and the briefing."""
    try:
        text = Path(path).read_text()
    except OSError:
        return {"rules": [], "reviews": [], "text": ""}
    sec, rules, reviews = None, [], []
    for line in text.splitlines():
        if line.startswith("## "):
            h = line[3:].lower()
            sec = "rules" if "rule" in h else "reviews" if "review" in h else None
        elif line.startswith("- ") and sec:
            (rules if sec == "rules" else reviews).append(line[2:].strip())
    return {"rules": rules[:20], "reviews": reviews[-12:][::-1], "text": text}


def _when(fid: str, doc: dict) -> datetime | None:
    for s in (str(doc.get("at", "")), fid.replace("_", " ")):
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H%M"):
            try:
                return datetime.strptime(s[:16] if ":" in s else s[:15], fmt).replace(tzinfo=ET)
            except ValueError:
                pass
    return None


def _num(x, lo=None, hi=None):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v or (lo is not None and v < lo) or (hi is not None and v > hi):
        return None
    return v


def step(state: dict | None, q: dict, odds: dict, now: datetime, inbox: list, lessons: dict | None = None) -> dict | None:
    """Advance Claude's account one run. Returns the new state (None until it can open on a market day)."""
    now = now.astimezone(ET)
    today, stamp = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d %H:%M")
    L = LIMITS

    def tradable(t):
        if t not in q:
            return False
        if t in paper.CRYPTO:
            return True
        return paper.stocks_trading(now) and q[t][1] == today

    if state is None:
        if BENCH not in q or not tradable(BENCH):
            return None
        px = q[BENCH][0]
        state = {"start": today, "cash0": START_CASH, "cash": START_CASH, "positions": {},
                 "bench": {"t": BENCH, "qty": START_CASH / (px * (1 + L["slip"])), "px": px},
                 "day": {"date": today, "start": START_CASH}, "trades": [], "equity": [], "intraday": [],
                 "rules": L, "done": {}, "files_done": [], "journal": [], "forecasts": [], "graded": []}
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

    def trade(t, side, qty, px, why, **extra):
        rec = {"id": f"{side[0].upper()}-{now.strftime('%Y%m%d-%H%M')}-{t}", "at": stamp, "t": t, "side": side,
               "qty": round(qty, 6), "px": _r(px, 4), "value": _r(qty * px), "why": str(why or "")[:240], **extra}
        state["trades"].insert(0, rec)
        del state["trades"][400:]
        return rec

    def sell(t, frac, why):
        p, fill = P[t], q[t][0] * (1 - L["slip"])
        qty = p["qty"] * frac
        pl = qty * (fill - p["cost"])
        extra = {"pl": _r(pl), "plp": round(fill / p["cost"] - 1, 4)}
        if frac >= 0.999:
            held = (now.date() - datetime.strptime(p["since"], "%Y-%m-%d").date()).days
            extra.update(entry=p.get("id"), thesis=p.get("thesis", ""), p_up=p.get("p_up"), days=held)
        trade(t, "sell", qty, fill, why, **extra)
        state["cash"] += qty * fill
        if frac >= 0.999:
            del P[t]
        else:
            p["qty"] -= qty

    # 1. hard stops, before anything else
    for t in list(P):
        if tradable(t) and q[t][0] <= P[t]["stop_px"]:
            sell(t, 1.0, f"stop-loss hit at {q[t][0]:,.2f}")

    # 2. new decisions from the inbox
    capped = equity() < state["day"]["start"] * (1 - L["day_cap"])
    state["capped"] = capped

    def buy(o, oid):
        t = str(o.get("t", "")).upper()
        if t not in q:
            return "skipped: no price for this symbol"
        if not tradable(t):
            return None
        w = _num(o.get("weight"), 0.005, 1)
        pu = _num(o.get("p_up"), 0, 1)
        if w is None or pu is None:
            return "skipped: needs weight (0-0.15) and p_up (0-1)"
        if capped:
            return "skipped: daily loss limit reached"
        px = q[t][0]
        seen = _num(o.get("seen_px"), 0)
        if seen and px > seen * (1 + L["max_drift"]):
            return f"skipped: price ran up {px / seen - 1:.1%} since the decision"
        if t not in P and len(P) >= L["max_pos"]:
            return f"skipped: already at {L['max_pos']} positions"
        eq = equity()
        have = P[t]["qty"] * P[t]["px"] if t in P else 0.0
        spend = min(min(w, L["max_size"]) * eq, L["max_size"] * eq - have, state["cash"] - L["cash_floor"] * eq)
        if spend < 0.01 * eq:
            return "skipped: no room (cash floor or position cap)"
        fill = px * (1 + L["slip"])
        qty = spend / fill
        stop = min(_num(o.get("stop"), 0.01, 1) or L["default_stop"], L["max_stop"])
        tgt = _num(o.get("target"), 0.001, 10)
        state["cash"] -= qty * fill
        if t in P:  # adding to a position: average the cost, keep the tighter of the two stops
            p = P[t]
            p["cost"] = (p["qty"] * p["cost"] + qty * fill) / (p["qty"] + qty)
            p["qty"] += qty
            p["stop_px"] = max(p["stop_px"], _r(fill * (1 - stop), 4))
        else:
            P[t] = {"qty": qty, "cost": fill, "px": px, "peak": px, "since": today, "id": oid,
                    "stop_px": _r(fill * (1 - stop), 4), "target_px": _r(fill * (1 + tgt), 4) if tgt else None,
                    "thesis": str(o.get("thesis", ""))[:400], "p_up": pu,
                    "horizon": int(_num(o.get("horizon_days"), 1, 400) or 21)}
        trade(t, "buy", qty, fill, o.get("thesis", ""), p_up=pu, order=oid)
        return f"filled {qty:,.4f} at {fill:,.2f}"

    def sell_order(o):
        t = str(o.get("t", "")).upper()
        if t not in P:
            return "skipped: not held"
        if not tradable(t):
            return None
        frac = _num(o.get("fraction"), 0.01, 1) or 1.0
        sell(t, frac, o.get("why") or o.get("thesis") or "Claude's exit")
        return f"sold {frac:.0%} at {q[t][0] * (1 - L['slip']):,.2f}"

    def stop_order(o):
        t = str(o.get("t", "")).upper()
        if t not in P:
            return "skipped: not held"
        s = _num(o.get("stop"), 0.01, L["max_stop"])
        if s is None:
            return f"skipped: stop must be between 1% and {L['max_stop']:.0%} under the cost"
        P[t]["stop_px"] = _r(max(P[t]["cost"], P[t]["peak"]) * (1 - s), 4)
        if _num(o.get("target"), 0.001, 10):
            P[t]["target_px"] = _r(P[t]["cost"] * (1 + float(o["target"])), 4)
        return f"stop moved to {P[t]['stop_px']:,.2f}"

    done, files_done = state["done"], state["files_done"]
    for fid, doc in inbox:
        if fid in files_done:
            continue
        at = _when(fid, doc)
        if at is None or at > now + timedelta(minutes=5) or at.strftime("%Y-%m-%d") < state["start"]:
            files_done.append(fid)  # misdated or from before the account opened
            continue
        expired = (now - at).total_seconds() > L["ttl_hours"] * 3600
        if not any(j["id"] == fid for j in state["journal"]):
            entry = {"id": fid, "at": at.strftime("%Y-%m-%d %H:%M"), "summary": str(doc.get("summary", ""))[:600],
                     "results": []}
            if doc.get("error"):
                entry["summary"] = f"Unreadable decision file: {doc['error']}"
            state["journal"].insert(0, entry)
            del state["journal"][60:]
            mk = doc.get("market") if isinstance(doc.get("market"), dict) else {}
            if str(mk.get("regime", "")).lower() in REGIMES:
                state["market"] = {"regime": str(mk["regime"]).lower(), "summary": str(mk.get("summary", ""))[:400],
                                   "d": at.strftime("%Y-%m-%d"), "id": fid}
            for f in doc.get("forecasts") or []:
                t = str(f.get("t", "")).upper()
                if t not in q:
                    continue
                y = _num(f.get("y"), 0, 1)
                if y is not None:  # 1-year view, used by the Model account's buy ranking
                    state.setdefault("views", {})[t] = {"y": round(y, 3), "d": at.strftime("%Y-%m-%d"), "id": fid}
                for h, n in HORIZONS.items():
                    p = _num(f.get(h), 0, 1)
                    if p is not None:
                        state["forecasts"].append({"id": fid, "t": t, "h": h, "n": n, "d": q[t][1], "px": _r(q[t][0], 4),
                                                   "p": round(p, 3), "pm": round(odds[t][h], 3) if h in odds.get(t, {}) else None})
        entry = next(j for j in state["journal"] if j["id"] == fid)
        orders = doc.get("orders") or []
        order_ix = sorted(range(len(orders)), key=lambda i: 0 if str(orders[i].get("side")) == "sell" else 1)
        pending = False
        for i in order_ix:
            o, oid = orders[i], f"{fid}#{i}"
            if oid in done:
                continue
            side = str(o.get("side", "")).lower()
            res = buy(o, oid) if side == "buy" else sell_order(o) if side == "sell" else stop_order(o) if side == "stop" \
                else "skipped: side must be buy, sell or stop"
            if res is None:
                if not expired:
                    pending = True
                    continue
                res = "expired: market closed before it could fill"
            done[oid] = res
            entry["results"].append({"t": str(o.get("t", "")).upper(), "side": side, "result": res})
        if not pending:
            files_done.append(fid)
    del files_done[:-300]
    if len(done) > 800:
        for k in list(done)[:-800]:
            del done[k]
    if lessons is not None:
        state["lessons"] = {k: lessons[k] for k in ("rules", "reviews")}
    return paper._record(state, now, {"capped": capped})


def grade(state: dict, watch: dict) -> dict:
    """Score forecasts whose horizon has passed against the daily closes; Claude next to the model."""
    if not state:
        return state
    closes = {it["ticker"]: (it.get("d") or [], it.get("c") or []) for it in (watch or {}).get("items", [])}
    keep = []
    for f in state.get("forecasts", []):
        d, c = closes.get(f["t"], ([], []))
        later = [i for i, day in enumerate(d) if day > f["d"]]
        if len(later) >= f["n"]:
            out = c[later[f["n"] - 1]]
            state["graded"].insert(0, {**f, "out": _r(out, 4), "up": out > f["px"], "ret": round(out / f["px"] - 1, 4),
                                       "on": d[later[f["n"] - 1]]})
        else:
            keep.append(f)
    state["forecasts"] = keep[-1500:]
    del state["graded"][1500:]
    state["score"] = scorecard(state["graded"])
    return state


def scorecard(graded: list) -> dict:
    """Brier score and hit rate for Claude and the model, per horizon, with Claude's calibration buckets."""
    res = {}
    for h in ("w", "m", "all"):
        G = [g for g in graded if h == "all" or g["h"] == h]
        if not G:
            continue
        both = [g for g in G if g.get("pm") is not None]
        brier = lambda xs, k: round(sum((x[k] - x["up"]) ** 2 for x in xs) / len(xs), 4) if xs else None
        hit = lambda xs, k: round(sum((x[k] >= .5) == x["up"] for x in xs) / len(xs), 4) if xs else None
        res[h] = {"n": len(G), "up_rate": round(sum(g["up"] for g in G) / len(G), 4),
                  "claude": {"brier": brier(G, "p"), "hit": hit(G, "p")},
                  "model": {"brier": brier(both, "pm"), "hit": hit(both, "pm"), "n": len(both)},
                  "claude_same": {"brier": brier(both, "p")},
                  "coin": 0.25,
                  "buckets": [{"range": f"{lo:.0%}–{min(hi, 1):.0%}", "n": len(B), "said": round(sum(b["p"] for b in B) / len(B), 3),
                               "happened": round(sum(b["up"] for b in B) / len(B), 3)}
                              for lo, hi in BUCKETS for B in [[g for g in G if lo <= g["p"] < hi]] if B]}
    return res


def readiness(state: dict, model_ret: float | None) -> list:
    """The checklist that has to pass, in simulation, before real money is considered."""
    S, sc = state.get("stats", {}), (state.get("score") or {}).get("all", {})
    days = len(state.get("equity", []))
    closed = S.get("closed", 0)
    ret, bench = S.get("ret", 0), S.get("bench_ret", 0)
    cb, mb = (sc.get("claude_same") or {}).get("brier"), (sc.get("model") or {}).get("brier")
    return [
        {"k": "Track record of at least 60 market days", "ok": days >= 60, "v": f"{days} days"},
        {"k": "At least 30 closed trades", "ok": closed >= 30, "v": f"{closed} closed"},
        {"k": "Ahead of buying and holding VOO", "ok": ret > bench, "v": f"{ret:+.1%} vs {bench:+.1%}"},
        {"k": "Ahead of the Model portfolio", "ok": model_ret is not None and ret > model_ret,
         "v": f"{ret:+.1%} vs {model_ret:+.1%}" if model_ret is not None else "no data"},
        {"k": "At least 200 graded probability forecasts", "ok": sc.get("n", 0) >= 200, "v": f"{sc.get('n', 0)} graded"},
        {"k": "Forecasts better calibrated than the model (lower Brier score)", "ok": bool(cb is not None and mb is not None and cb < mb),
         "v": f"{cb:.3f} vs {mb:.3f}" if cb is not None and mb is not None else "not enough data"},
        {"k": "Maximum drawdown smaller than 15%", "ok": days >= 20 and S.get("max_dd", 0) > -0.15, "v": f"{S.get('max_dd', 0):.1%}"},
    ]


def run(prev_path: Path, out: Path, q: dict, analysis: dict, watch: dict, now: datetime, model_ret: float | None = None,
        inbox_dir: Path = INBOX, lessons_path: Path = LESSONS):
    """Load Claude's account, advance it, grade forecasts and write paper_claude.json to `out`."""
    try:
        state = json.loads(Path(prev_path).read_text())
    except (OSError, ValueError):
        state = None
    new = step(state, q, model_odds(analysis), now, read_inbox(inbox_dir), read_lessons(lessons_path))
    if new is None:
        if state is not None and Path(prev_path).resolve() != (out / "paper_claude.json").resolve():
            (out / "paper_claude.json").write_text(json.dumps(state, separators=(",", ":")))
        return state
    grade(new, watch)
    new["ready"] = readiness(new, model_ret)
    (out / "paper_claude.json").write_text(json.dumps(new, separators=(",", ":")))
    return new


# ---------------------------------------------------------------- the briefing a Claude session reads

def _load(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _pct(x, d=1):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def brief(base: Path = ROOT / "site" / "data", now: datetime | None = None) -> str:
    """Everything a Claude session needs to decide, as Markdown."""
    now = (now or datetime.now(ET)).astimezone(ET)
    D = {n: _load(Path(base) / f"{n}.json") for n in ("watch", "minute", "analysis", "report", "paper", "paper_momentum", "paper_claude", "lab")}
    W, A, C = D["watch"] or {}, D["analysis"] or {}, D["paper_claude"]
    q = paper.quotes(W, D["minute"])
    od = model_odds(A)
    items = {it["ticker"]: it for it in W.get("items", [])}
    lessons = read_lessons()
    out = [f"# Pilot briefing · {now:%a %b %-d %Y, %-I:%M %p} ET",
           f"Stock market {'OPEN' if paper.stocks_trading(now) else 'CLOSED'} · data generated {W.get('generated_at', '?')} UTC"
           " · prices are the latest the bot recorded (up to ~15 minutes old)."]

    # account
    out.append("\n## Your account (simulated, $100,000 start)")
    if not C:
        out.append("Not opened yet: it opens on the first bot run during market hours. Your first orders open it.")
        held = {}
    else:
        S = C["stats"]
        m = (D["paper"] or {}).get("stats", {}).get("ret")
        mo = (D["paper_momentum"] or {}).get("stats", {}).get("ret")
        out.append(f"Equity ${S['equity']:,.0f} ({_pct(S['ret'], 2)} since {C['start']}) · VOO {_pct(S['bench_ret'], 2)}"
                   f" · Model {_pct(m, 2)} · Momentum {_pct(mo, 2)} · today {_pct(S['day_ret'], 2)}"
                   f" · max drawdown {_pct(S['max_dd'])} · cash {S['cash_pct']:.0%} · {S['closed']} closed trades, {S['wins']} wins")
        if C.get("capped"):
            out.append("**Daily loss limit reached: no new buys until tomorrow.**")
        held = C["positions"]
        if held:
            out.append("\n| Symbol | Weight | P/L | Held | Stop | Target | Your p_up | Model 1M/1Y now | Thesis |\n|---|---|---|---|---|---|---|---|---|")
            for t, p in sorted(held.items(), key=lambda kv: -kv[1]["qty"] * kv[1]["px"]):
                days = (now.date() - datetime.strptime(p["since"], "%Y-%m-%d").date()).days
                o = od.get(t, {})
                out.append(f"| {t} | {p['qty'] * p['px'] / S['equity']:.1%} | {_pct(p['px'] / p['cost'] - 1)} | {days}d"
                           f" | {p['stop_px']:,.2f} | {p['target_px'] or '–'} | {p.get('p_up', 0):.0%}"
                           f" | {o.get('m', 0):.0%} / {o.get('y', 0):.0%} | {p.get('thesis', '')[:140]} |")
        last = (C.get("journal") or [None])[0]
        if last:
            out.append(f"\nLast decision ({last['at']}): " + ("; ".join(f"{r['side']} {r['t']}: {r['result']}" for r in last["results"]) or "no orders")
                       + (" · some orders still waiting for the market" if last["id"] not in C.get("files_done", []) else ""))

    # what to learn from
    out.append("\n## Review these first (write a lesson for each in pilot/lessons.md under '## Trade reviews')")
    reviewed = lessons["text"]
    todo = [x for x in (C or {}).get("trades", []) if x["side"] == "sell" and x.get("entry") and x["id"] not in reviewed]
    for x in todo[:10]:
        out.append(f"- [{x['id']}] {x['t']} closed {x['at']}: {_pct(x.get('plp'))} (${x.get('pl', 0):+,.0f}) after {x.get('days', '?')} days."
                   f" Exit: {x['why']}. Entry thesis (you said p_up {x.get('p_up') or 0:.0%}): {x.get('thesis', '')[:200]}")
    if not todo:
        out.append("- No closed trades waiting for review.")
    sc = (C or {}).get("score") or {}
    out.append("\n## Forecast scorecard (Brier score: lower is better; a coin flip scores 0.250)")
    if not sc:
        out.append("No forecasts graded yet: 1-week forecasts are graded after 5 sessions, 1-month after 21.")
    for h, name in (("w", "1-week"), ("m", "1-month")):
        s = sc.get(h)
        if s:
            out.append(f"- {name}: {s['n']} graded · you {s['claude']['brier']} (hit {s['claude']['hit']:.0%})"
                       f" · model {s['model']['brier']} on the same calls (you {s['claude_same']['brier']})"
                       f" · actually up {s['up_rate']:.0%} of the time")
            out.append("  Calibration (you said → happened): " + ", ".join(f"{b['range']}: {b['said']:.0%}→{b['happened']:.0%} (n={b['n']})" for b in s["buckets"]))
    recent = [g for g in (C or {}).get("graded", [])][:12]
    if recent:
        out.append("  Latest graded: " + "; ".join(f"{g['t']} {g['h']} {g['d']}: you {g['p']:.0%}, model {g['pm'] or 0:.0%} → {'UP' if g['up'] else 'DOWN'} {_pct(g['ret'])}" for g in recent))

    out.append("\n## Your lessons so far (pilot/lessons.md)")
    out += [f"- {r}" for r in lessons["rules"]] or ["- None yet. Start the list as you learn."]
    if lessons["reviews"]:
        out.append("Recent reviews:")
        out += [f"- {r}" for r in lessons["reviews"][:6]]

    # market
    R = D["report"] or {}
    out.append(f"\n## Market brief ({R.get('as_of', '?')})\n{R.get('headline', '')}")
    for sec in [x for x in (R.get("sections") or []) if x.get("items")][:3]:
        out.append(f"**{sec['title']}**: " + " ".join(i["text"] for i in sec.get("items", [])[:6]))

    out.append("\n## Symbols you can trade (the watchlist)\n"
               "Model p = the bot's calibrated probability the price is higher after 1 week / 1 month / 1 year; "
               "skill = its accuracy minus always guessing 'up' in walk-forward tests (near 0 means no real edge).\n"
               "Technicals = TradingView-style rating from 26 indicators on daily / weekly bars (sell-neutral-buy votes).\n"
               "\n| Symbol | Price | 1D | 3M | From 1Y high | RSI | Trend | Model p 1W/1M/1Y | 1M skill | Pattern (odds up 1M) | Technicals 1D / 1W | Options |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t, it in items.items():
        s = (A.get("stocks") or {}).get(t, {})
        ml, o, opt = s.get("ml") or {}, s.get("odds") or {}, s.get("options") or {}
        pr = q.get(t, (it.get("close"), it.get("as_of"), ""))
        out.append(f"| {t}{' (held)' if t in held else ''} | {pr[0]:,.2f} {pr[2]} | {_pct(it.get('change_1d'))} | {_pct(it.get('ret_3m'))}"
                   f" | {_pct(it.get('from_high'))} | {it.get('rsi', '–')} | {it.get('trend', '–')}"
                   f" | {'/'.join(format(ml[k]['p'], '.0%') if ml.get(k) else '–' for k in ('week', 'month', 'year'))}"
                   f" | {_pct((ml.get('month') or {}).get('skill'))} | {o.get('name', '–')} ({o.get('p_up', 0):.0%})"
                   f" | {_tech(s, 'd')} / {_tech(s, 'w')}"
                   f" | {('IV ' + format(opt['iv'], '.0%') + ', ' + opt.get('pricing', '')) if opt.get('iv') else '–'} |")
    tt = ((D["lab"] or {}).get("tech_test") or {}).get("daily") or {}
    if tt.get("levels"):
        b = tt["base"]["21"]["up"] if "21" in tt["base"] else tt["base"].get(21, {}).get("up")
        ups = {w: (v.get("21") or v.get(21))["up"] for w, v in tt["levels"].items()}
        lv = "; ".join(f"{w} {u:.0%}" for w, u in ups.items())
        spread = max(ups.values()) - min(ups.values())
        verdict = ("barely differs between ratings, so it has not predicted direction on its own" if spread < 0.04
                   else f"differs by {spread:.0%} between ratings")
        out.append(f"\nHow the daily technical rating has done (this list since {tt['since']}, {tt['n']:,} days): share up 21 days later by rating: {lv}"
                   f" (all days: {b:.0%}). The share {verdict}. See the Strategy lab for it as a hold-only-while-Buy filter"
                   f" (in testing it cut drawdowns but gave up return). Use it for risk and timing, not as a reason on its own.")
    out.append("\nThe model's own track record on live month-ahead calls: " + (
        f"{A['track']['n']} graded, hit {A['track']['hit']:.0%} vs always-up {A['track']['always_up']:.0%}, Brier {A['track']['brier']} vs base {A['track']['brier_base']}."
        if A.get("track") else "not available."))
    out.append(f"\n## Hard limits (the bot enforces these; orders outside them are skipped)\n"
               f"Max {LIMITS['max_pos']} positions · max {LIMITS['max_size']:.0%} of equity per symbol · keep {LIMITS['cash_floor']:.0%} cash"
               f" · stop-loss default {LIMITS['default_stop']:.0%}, widest {LIMITS['max_stop']:.0%} · no new buys after a {LIMITS['day_cap']:.0%} down day"
               f" · buys skipped if the price ran up more than {LIMITS['max_drift']:.0%} before the fill · orders expire after {LIMITS['ttl_hours']}h"
               f" · long only, no leverage · stocks fill 9:30 AM-4:00 PM ET on market days, BTC-USD any time.")
    return "\n".join(out)


def _tech(s: dict, k: str) -> str:
    r = ((s.get("tech") or {}).get(k) or {}).get("summary") or {}
    return f"{r['word']} ({r['sell']}-{r['neutral']}-{r['buy']})" if r.get("word") else "–"


TEMPLATE = {
    "at": "YYYY-MM-DD HH:MM",
    "summary": "Two or three sentences: your read of the market and why you are (or are not) trading.",
    "orders": [
        {"side": "buy", "t": "MSFT", "weight": 0.10, "p_up": 0.62, "horizon_days": 21, "stop": 0.08, "target": 0.10,
         "thesis": "Why, what would prove you wrong, and which lesson you applied."},
        {"side": "sell", "t": "TSLA", "fraction": 1.0, "why": "What changed since the entry."},
        {"side": "stop", "t": "AAPL", "stop": 0.05, "why": "Tighten the stop to lock in a gain."},
    ],
    "market": {"regime": "neutral", "summary": "One or two sentences: the day's market trend from the news (rates, macro, sectors)."},
    "forecasts": [{"t": "VOO", "w": 0.56, "m": 0.62, "y": 0.68}],
}


def check(path: Path, base: Path = ROOT / "site" / "data") -> tuple[bool, str]:
    """Validate a decision file, stamp each buy with the price it was decided at, and say what will happen."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return False, f"cannot read {path}: {exc}"
    errs, notes = [], []
    if not re.fullmatch(r"\d{4}-\d\d-\d\d_\d{4}", Path(path).stem):
        errs.append("file name must be YYYY-MM-DD_HHMM.json (Eastern time)")
    if _when(Path(path).stem, doc) is None:
        errs.append('"at" must be "YYYY-MM-DD HH:MM" (Eastern time)')
    W = _load(Path(base) / "watch.json") or {}
    q = paper.quotes(W, _load(Path(base) / "minute.json"))
    C = _load(Path(base) / "paper_claude.json") or {}
    held = C.get("positions", {})
    total = 0.0
    for i, o in enumerate(doc.get("orders") or []):
        t, side = str(o.get("t", "")).upper(), str(o.get("side", "")).lower()
        tag = f"order {i + 1} ({side} {t})"
        if side not in ("buy", "sell", "stop"):
            errs.append(f"{tag}: side must be buy, sell or stop")
        elif t not in q:
            errs.append(f"{tag}: {t} is not on the watchlist, so the bot has no price for it")
        elif side == "buy":
            w, pu = _num(o.get("weight"), 0.005, LIMITS["max_size"]), _num(o.get("p_up"), 0, 1)
            if w is None:
                errs.append(f"{tag}: weight must be between 0.005 and {LIMITS['max_size']}")
            if pu is None:
                errs.append(f"{tag}: p_up (your probability this trade is profitable at horizon_days) is required, 0-1")
            if o.get("stop") is not None and _num(o.get("stop"), 0.01, LIMITS["max_stop"]) is None:
                errs.append(f"{tag}: stop must be between 0.01 and {LIMITS['max_stop']}")
            if not str(o.get("thesis", "")).strip():
                errs.append(f"{tag}: write a thesis")
            o["seen_px"] = _r(q[t][0], 4)
            total += w or 0
        elif side in ("sell", "stop") and t not in held:
            notes.append(f"{tag}: not held right now, so it will be skipped")
    for f in doc.get("forecasts") or []:
        t = str(f.get("t", "")).upper()
        if t not in q:
            errs.append(f"forecast {t}: not on the watchlist")
        for h in (*HORIZONS, "y"):
            if h in f and _num(f[h], 0, 1) is None:
                errs.append(f"forecast {t}: {h} must be a probability between 0 and 1")
    if not doc.get("summary"):
        errs.append("write a summary")
    mk = doc.get("market")
    if mk is not None and (not isinstance(mk, dict) or str(mk.get("regime", "")).lower() not in REGIMES):
        errs.append(f"market: regime must be one of {', '.join(REGIMES)}")
    if errs:
        return False, "\n".join(f"✗ {e}" for e in errs)
    Path(path).write_text(json.dumps(doc, indent=1) + "\n")
    n_o, n_f = len(doc.get("orders") or []), len(doc.get("forecasts") or [])
    return True, "\n".join([f"✓ {n_o} orders ({total:.0%} of equity in buys), {n_f} forecasts. Buy prices stamped for the {LIMITS['max_drift']:.0%} drift guard.", *notes])
