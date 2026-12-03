"""Crypto-only refresh for when the US stock market is closed.

Stocks stop at the closing bell (the hard stop); crypto trades around the clock, so outside market
hours the bot refreshes only the crypto tickers and leaves every stock exactly as the close left it.
It starts from the last published data, swaps in fresh crypto prices, charts and live-odds inputs, and
re-scores the crypto forecasts with the already-trained models (no retraining; that happens on the
next market-hours run).
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from stockbot import data, ml, snapshot
from stockbot.analysis import pattern_series

CRYPTO = ("BTC-USD",)
FILES = ("latest", "watch", "week", "minute", "runs", "report", "reports", "analysis", "long", "paper", "lab", "paper_momentum", "paper_claude")


def market_open_now(now: datetime | None = None) -> bool:
    """True on weekdays from 9:30 AM to 4:30 PM Eastern (the close plus time to record closing prices)."""
    from zoneinfo import ZoneInfo

    now = now or datetime.now(ZoneInfo("America/New_York"))
    mins = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 30 <= mins <= 16 * 60 + 30


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def refresh(base: Path, out: Path, tickers=CRYPTO) -> list[str]:
    """Copy the last published data from `base` to `out`, then update only `tickers`. Returns updated tickers."""
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        src = base / f"{name}.json"
        if src.exists() and src.resolve() != (out / f"{name}.json").resolve():
            shutil.copy(src, out / f"{name}.json")
    docs = {name: _load(out / f"{name}.json") for name in FILES}
    if not docs["watch"] or not docs["analysis"]:
        raise data.DataError("no published data to update; run a full refresh first")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    market = data.completed_sessions(data.fetch_history("VOO", period="max"))
    market = market[market.index > market.index[-1] - pd.DateOffset(years=25)]
    names = snapshot.DEFAULT_WATCH
    done = []
    for t in tickers:
        try:
            full = data.completed_sessions(data.fetch_history(t, period="max"))
        except data.DataError:
            continue
        hist10 = full[full.index > full.index[-1] - pd.DateOffset(years=10)]
        item = snapshot.watch_item(t, hist10, names.get(t, ""))
        items = docs["watch"]["items"]
        old = next((i for i in items if i["ticker"] == t), None)
        if old:  # keep the same chart length as the rest of the list
            keep = len(old["d"])
            for k in ("d", "o", "h", "l", "c", "v"):
                item[k] = item[k][-keep:]
            items[items.index(old)] = item
        else:
            items.append(item)
        docs["long"]["items"].update(snapshot.build_long({t: full})["items"])
        for name, fetch in (("week", data.fetch_hourly), ("minute", data.fetch_minutes)):
            try:
                docs[name]["items"].update(snapshot.build_week({t: fetch(t)})["items"])
            except data.DataError:
                pass

        # live-odds inputs and today's odds from the trained models
        A = docs["analysis"]
        from stockbot.analysis import tech_ratings

        if t in A.get("stocks", {}):
            A["stocks"][t]["tech"] = tech_ratings(hist10)
        M = (A.get("ml") or {}).get("models") or {}
        h25 = full[full.index > full.index[-1] - pd.DateOffset(years=25)]
        if M:
            A["ml"].setdefault("live", {})[t] = ml.live_state(h25, market)
            feat, cols = ml.features(h25, market)
            row = feat[cols].iloc[-1]
            if row.notna().all():
                pat = pattern_series(h25).iloc[-1]
                for k, model in M.items():
                    cur = ((A["stocks"].get(t) or {}).get("ml") or {}).get(k)
                    if cur and t in model["stocks"]:
                        cur["p"] = ml._f(ml.apply_model(model, t, [float(row[c]) for c in model["cols"]], pat))
        done.append(t)

    for name in ("watch", "week", "minute", "long"):
        docs[name]["generated_at"] = stamp
    docs["analysis"]["crypto_refreshed_at"] = stamp
    for name in ("watch", "week", "minute", "long", "analysis"):
        (out / f"{name}.json").write_text(snapshot.dumps(docs[name]))
    # the practice account can still trade crypto; stocks wait for the open
    from stockbot import paper

    paper.run(out / "paper.json", out, docs["watch"], docs["minute"], docs["analysis"])
    return done
