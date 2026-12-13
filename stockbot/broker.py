"""Real-money mirror: copy the Claude practice account into an Alpaca brokerage account.

Off unless the owner turns it on. In GitHub: Settings -> Secrets and variables -> Actions.
  Secrets    ALPACA_KEY_ID, ALPACA_SECRET_KEY   (from alpaca.markets; never in code or chat)
  Variables  BROKER_ENABLED = 1                 the kill switch: delete it or set 0 to stop all orders
             ALPACA_LIVE    = 1                 real money; anything else uses Alpaca's paper account
             BROKER_CAP     = e.g. 1000         optional, can only LOWER the hard cap below

Each bot run during market hours, it makes the Alpaca account hold the same percentages as the
Claude account, scaled to the cap. Hard limits, enforced here whatever the practice account does:
  - at most $2,000 invested in total (HARD_CAP); at most 15% of the cap in one stock
  - US stocks and ETFs on the watchlist only (no crypto); never touches other symbols
  - limit orders only, good for the day, at most 0.5% through the last price
  - only while Alpaca says the market is open, and only from Claude data under 30 minutes old
  - no buys after the Alpaca account loses 3% in a day; sells always allowed
  - cancels its own unfilled orders before placing new ones, so orders never pile up

Logs never print balances or keys (the repository and its Actions logs are public).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from stockbot import paper

HARD_CAP = 2_000.0
LIMITS = {"max_weight": 0.15, "slip": 0.005, "min_trade": 10.0, "band": 0.10, "day_loss": 0.03, "fresh_min": 30}
PREFIX = "olympus-"
PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"


class Alpaca:
    def __init__(self, key: str, secret: str, live: bool):
        self.base = LIVE_URL if live else PAPER_URL
        self.h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Content-Type": "application/json"}

    def _req(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=self.h)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:200]
            raise RuntimeError(f"Alpaca {method} {path.split('?')[0]}: HTTP {e.code} {msg}") from None
        return json.loads(raw) if raw else None

    def account(self):
        return self._req("GET", "/v2/account")

    def clock(self):
        return self._req("GET", "/v2/clock")

    def positions(self):
        return self._req("GET", "/v2/positions")

    def open_orders(self):
        return self._req("GET", "/v2/orders?status=open&limit=500")

    def cancel(self, oid: str):
        return self._req("DELETE", f"/v2/orders/{oid}")

    def order(self, body: dict):
        return self._req("POST", "/v2/orders", body)


def plan(claude: dict, positions: list, cap: float, watch: set, day_loss: float, now: datetime) -> tuple[list, list]:
    """Orders that move the Alpaca holdings to the Claude account's weights x cap.

    Returns (orders, notes). Each order: {t, side, qty, px, value}. Pure function: no network.
    """
    L, notes = LIMITS, []
    stamp = (claude or {}).get("updated_at", "")
    try:
        age = now.astimezone(paper.ET).replace(tzinfo=None) - datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    except ValueError:
        return [], ["no Claude account data"]
    if age > timedelta(minutes=L["fresh_min"]):
        return [], [f"Claude account data is {int(age.total_seconds() // 60)} min old; waiting for a fresh run"]
    eq = (claude.get("stats") or {}).get("equity") or 0
    if eq <= 0:
        return [], ["Claude account has no equity yet"]
    ok = lambda t: t in watch and t not in paper.CRYPTO
    target = {}
    for t, p in (claude.get("positions") or {}).items():
        if ok(t):
            target[t] = min(L["max_weight"], p["qty"] * p["px"] / eq) * cap
    held = {p["symbol"]: p for p in positions or []}
    price = {t: float(p["current_price"]) for t, p in held.items() if p.get("current_price")}
    for t, p in (claude.get("positions") or {}).items():
        price.setdefault(t, float(p["px"]))
    orders = []
    for t in sorted(set(target) | {t for t in held if ok(t)}):
        have = float(held[t]["market_value"]) if t in held else 0.0
        want = target.get(t, 0.0)
        diff = want - have
        if abs(diff) < L["min_trade"] or (want and abs(diff) < L["band"] * want):
            continue
        px = price.get(t)
        if not px:
            notes.append(f"{t}: no price, skipped")
            continue
        if diff < 0:
            qty = float(held[t]["qty"]) if want == 0 else min(float(held[t]["qty"]), -diff / px)
            orders.append({"t": t, "side": "sell", "qty": round(qty, 6), "px": round(px * (1 - L["slip"]), 2),
                           "value": round(qty * px, 2)})
        else:
            orders.append({"t": t, "side": "buy", "qty": round(diff / px, 6), "px": round(px * (1 + L["slip"]), 2),
                           "value": round(diff, 2)})
    if day_loss <= -L["day_loss"]:
        n = sum(o["side"] == "buy" for o in orders)
        orders = [o for o in orders if o["side"] == "sell"]
        if n:
            notes.append(f"account down {-day_loss:.1%} today: {n} buys held back")
    # never more than the cap invested, counting sells first
    invested = sum(float(p["market_value"]) for t, p in held.items() if ok(t))
    room = cap - invested + sum(o["value"] for o in orders if o["side"] == "sell")
    kept = []
    for o in sorted(orders, key=lambda o: o["side"] != "sell"):
        if o["side"] == "buy":
            if room < L["min_trade"]:
                notes.append(f"{o['t']}: cap reached, buy skipped")
                continue
            if o["value"] > room:
                o["qty"], o["value"] = round(room / o["px"], 6), round(room, 2)
            room -= o["value"]
        kept.append(o)
    return kept, notes


def run(base: Path, now: datetime | None = None, client: Alpaca | None = None, env: dict | None = None) -> int:
    env = os.environ if env is None else env
    if env.get("BROKER_ENABLED") != "1":
        print("broker: off (set the BROKER_ENABLED variable to 1 to turn on)")
        return 0
    live = env.get("ALPACA_LIVE") == "1"
    mode = "LIVE (real money)" if live else "paper"
    if client is None:
        key, secret = env.get("ALPACA_KEY_ID"), env.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            print("broker: ALPACA_KEY_ID / ALPACA_SECRET_KEY secrets are missing; nothing done")
            return 0
        client = Alpaca(key, secret, live)
    try:
        lowered = float(env.get("BROKER_CAP") or HARD_CAP)
    except ValueError:
        lowered = HARD_CAP
    now = now or datetime.now(paper.ET)
    acct = client.account()
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        print(f"broker [{mode}]: the Alpaca account is blocked from trading; nothing done")
        return 0
    if not client.clock().get("is_open"):
        print(f"broker [{mode}]: market closed; nothing done")
        return 0
    cap = max(0.0, min(HARD_CAP, lowered, float(acct.get("equity") or 0)))
    last = float(acct.get("last_equity") or 0)
    day_loss = float(acct.get("equity") or 0) / last - 1 if last else 0.0
    for o in client.open_orders() or []:
        if str(o.get("client_order_id", "")).startswith(PREFIX):
            client.cancel(o["id"])
    claude = json.loads((Path(base) / "paper_claude.json").read_text())
    watch = {i["ticker"] for i in json.loads((Path(base) / "watch.json").read_text()).get("items", [])}
    orders, notes = plan(claude, client.positions(), cap, watch, day_loss, now)
    for n in notes:
        print(f"broker [{mode}]: {n}")
    stamp = now.strftime("%Y%m%d%H%M")
    for i, o in enumerate(orders):
        try:
            client.order({"symbol": o["t"], "qty": f"{o['qty']:.6f}", "side": o["side"], "type": "limit",
                          "time_in_force": "day", "limit_price": f"{o['px']:.2f}",
                          "client_order_id": f"{PREFIX}{stamp}-{i}-{o['t']}"})
            print(f"broker [{mode}]: {o['side']} {o['t']} (limit order placed)")
        except RuntimeError as exc:
            print(f"broker [{mode}]: {o['side']} {o['t']} failed: {exc}")
    if not orders:
        print(f"broker [{mode}]: in line with the Claude account; no orders")
    return 0
