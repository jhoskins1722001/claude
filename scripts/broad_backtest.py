"""Broad-list backtest: the lab's main strategies on the S&P 500 as it was at each date.

The Strategy lab tests on today's 17-name watchlist, which was picked because those names already
won (survivorship / hindsight bias). This script rebuilds S&P 500 membership for every month since
2014 from Wikipedia's current list and its change log, downloads prices for every stock that was a
member, and runs the same strategies on that point-in-time list, next to the same code run on the
watchlist and plain VOO.

Remaining bias: stocks Yahoo no longer has (bought out, bankrupt) can't be priced; the share of
member-months covered is reported. Missing names were more often losers, so results are still
somewhat optimistic.

Runs in GitHub Actions (needs Wikipedia and Yahoo): python scripts/broad_backtest.py site/data
Writes lab_broad.json and lab_broad.md.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SINCE = "2014-01-01"
LOOKBACK_FROM = "2012-06-01"
COST = 0.0005  # per unit of turnover, same as the lab
START = 10_000.0
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
UA = "Mozilla/5.0 (compatible; olympus-stockbot-backtest/1.0)"


def yahoo(sym: str) -> str:
    return str(sym).strip().upper().replace(".", "-")


API = "https://en.wikipedia.org/w/api.php"
TITLE = "List of S&P 500 companies"


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")


def _tables(html: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    tables = [_flat(t) for t in pd.read_html(io.StringIO(html))]
    cur = next((t for t in tables if any(c.lower() in ("symbol", "ticker") for c in t.columns)), None)
    chg = next((t for t in tables if any("removed" in c.lower() for c in t.columns)
                and any("added" in c.lower() for c in t.columns)), None)
    return cur, chg


def _revision(before: str) -> int | None:
    from urllib.parse import urlencode
    q = urlencode({"action": "query", "prop": "revisions", "titles": TITLE, "rvlimit": 1, "rvdir": "older",
                   "rvstart": before + "T00:00:00Z", "rvprop": "ids|timestamp", "format": "json"})
    pages = json.loads(_get(f"{API}?{q}"))["query"]["pages"]
    revs = next(iter(pages.values())).get("revisions") or []
    return revs[0]["revid"] if revs else None


def fetch_wiki() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Today's members, and the change log (from today's page, or the newest older version that has it)."""
    cur, chg = _tables(_get(WIKI))
    if cur is None:
        raise SystemExit("no current-members table on the Wikipedia page")
    asof = pd.Timestamp.today().strftime("%Y-%m-%d")
    if chg is None:
        for before in ("2026-09-01", "2026-06-01", "2026-03-01", "2025-12-01", "2025-09-01", "2025-06-01", "2025-01-01", "2024-06-01"):
            rid = _revision(before)
            if rid:
                _, chg = _tables(_get(f"https://en.wikipedia.org/w/index.php?oldid={rid}"))
                if chg is not None:
                    asof = before
                    print(f"change log taken from the page as of {before} (revision {rid})", flush=True)
                    break
    if chg is None:
        raise SystemExit("no change log found on the page or its older versions")
    print("changes table columns:", list(chg.columns), "rows:", len(chg), flush=True)
    return cur, chg, asof


def later_additions(cur: pd.DataFrame, changes: list, asof: str) -> list:
    """Stocks added after the change log's date (from 'Date added'); what they replaced is unknown."""
    col = next((c for c in cur.columns if "added" in c.lower()), None)
    if col is None:
        return []
    known = {a for _, a, _ in changes if a}
    out = []
    for _, r in cur.iterrows():
        d, t = pd.to_datetime(str(r[col]), errors="coerce"), yahoo(r["Symbol"])
        if not pd.isna(d) and d >= pd.Timestamp(asof) and t not in known:
            out.append((d.normalize(), t, None))
    return out


def _flat(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        cols = []
        for c in df.columns:
            parts = [str(x) for x in c if "Unnamed" not in str(x)]
            parts = [x for i, x in enumerate(parts) if x not in parts[:i]]
            cols.append(" ".join(parts).strip())
        df.columns = cols
    else:
        df.columns = [str(c) for c in df.columns]
    return df


def parse_changes(changes: pd.DataFrame) -> list[tuple[pd.Timestamp, str | None, str | None]]:
    """[(date, added, removed)] from Wikipedia's 'Selected changes' table (two-row header)."""
    df = _flat(changes)
    col = {c.lower(): c for c in df.columns}
    date_c = next((c for k, c in col.items() if "date" in k or "effective" in k), df.columns[0])

    def tick(side):
        return next((c for k, c in col.items() if side in k and ("ticker" in k or "symbol" in k)),
                    next(c for k, c in col.items() if side in k))
    add_c, rem_c = tick("added"), tick("removed")
    print("using columns:", date_c, "|", add_c, "|", rem_c, flush=True)
    out = []
    for _, r in df.iterrows():
        d = pd.to_datetime(str(r[date_c]), errors="coerce")
        if pd.isna(d):
            continue
        a = yahoo(r[add_c]) if isinstance(r[add_c], str) and r[add_c].strip() else None
        x = yahoo(r[rem_c]) if isinstance(r[rem_c], str) and r[rem_c].strip() else None
        out.append((d.normalize(), a, x))
    return sorted(out, key=lambda t: t[0], reverse=True)


def membership(current: list[str], changes: list[tuple], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean frame (dates x tickers): was the ticker in the index on that date.

    Walks back from today's list: a change on day d added `a` and removed `x`, so before d the
    index held `x` instead of `a`.
    """
    members = set(current)
    ch = sorted(changes, key=lambda t: t[0], reverse=True)
    snap, i = {}, 0
    for d in sorted(dates, reverse=True):
        while i < len(ch) and ch[i][0] > d:
            _, a, x = ch[i]
            if a:
                members.discard(a)
            if x:
                members.add(x)
            i += 1
        snap[d] = set(members)
    tickers = sorted(set().union(*snap.values()))
    return pd.DataFrame({t: [t in snap[d] for d in dates] for t in tickers}, index=dates)


def download(tickers: list[str]) -> pd.DataFrame:
    import yfinance as yf

    closes = []
    for k in range(0, len(tickers), 100):
        chunk = tickers[k:k + 100]
        df = yf.download(chunk, start=LOOKBACK_FROM, auto_adjust=True, progress=False, threads=True, group_by="column")
        c = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": chunk[0]})
        closes.append(c)
    px = pd.concat(closes, axis=1)
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.loc[:, ~px.columns.duplicated()].sort_index()


# ---- strategies -------------------------------------------------------------------------------

def _monthly(px: pd.DataFrame) -> pd.DataFrame:
    """Month-end prices, carrying the last price of a stock whose data stopped (bought out: cash)."""
    return px.resample("ME").last()


def momentum(px: pd.DataFrame, member: pd.DataFrame | None, top: int) -> pd.Series:
    """Monthly: hold the `top` best 12-month returns skipping the latest month, equally weighted."""
    m = _monthly(px)
    score = m.shift(1) / m.shift(12) - 1
    fwd = m.shift(-1) / m - 1
    rets, prev = {}, set()
    for d in m.index:
        if d < pd.Timestamp(SINCE) - pd.offsets.MonthEnd(1):
            continue
        s = score.loc[d].dropna()
        ok = s.index[m.loc[d, s.index].notna()]
        if member is not None:
            mem = member.reindex([d], method="ffill").iloc[0]
            ok = [t for t in ok if mem.get(t, False)]
        pick = list(s[ok].sort_values(ascending=False).index[:top])
        if not pick or d == m.index[-1]:
            continue
        r = fwd.loc[d, pick].fillna(0.0).mean()  # data stopped mid-month: treat as held in cash
        turnover = len(set(pick) ^ prev) / top
        rets[d + pd.offsets.MonthEnd(1)] = r - COST * turnover
        prev = set(pick)
    return pd.Series(rets).sort_index()


def daily_weights_strategy(px: pd.DataFrame, member: pd.DataFrame | None, rule: str) -> pd.Series:
    """Daily, per stock: equal slice for every member; the slice is invested while the rule says so."""
    c = px.ffill(limit=5)
    r = c.pct_change(fill_method=None)
    if rule == "hold":
        on = c.notna()
    elif rule == "trend200":
        on = c > c.rolling(200).mean()
    elif rule == "golden":
        on = c.rolling(50).mean() > c.rolling(200).mean()
    else:
        raise ValueError(rule)
    avail = c.notna() & c.rolling(200).count().ge(200 if rule != "hold" else 1)
    if member is not None:
        mem = member.reindex(c.index, method="ffill").reindex(columns=c.columns, fill_value=False).fillna(False)
        avail &= mem.astype(bool)
    n = avail.sum(axis=1).replace(0, np.nan)
    w = (on & avail).astype(float).div(n, axis=0).shift(1).fillna(0.0)  # decided on yesterday's close
    gross = (w * r.fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)
    out = gross - COST * turnover
    return out[out.index >= SINCE]


def stats(ret: pd.Series, bench: pd.Series, periods: int) -> dict:
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    years = len(ret) / periods
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    b = bench.reindex(ret.index).dropna()
    beq = (1 + b).cumprod()
    bc = beq.iloc[-1] ** (1 / (len(b) / periods)) - 1 if len(b) else 0.0
    vol = ret.std() * np.sqrt(periods)
    yearly = (1 + ret).groupby(ret.index.year).prod() - 1
    by = (1 + b).groupby(b.index.year).prod() - 1
    return {"end": round(float(START * eq.iloc[-1])), "cagr": round(float(cagr), 4), "vs_voo": round(float(cagr - bc), 4),
            "max_dd": round(float(dd), 4), "sharpe": round(float(ret.mean() * periods / vol), 2) if vol else None,
            "years_beat_voo": f"{int((yearly > by.reindex(yearly.index)).sum())}/{len(yearly)}"}


def run_all(px: pd.DataFrame, member: pd.DataFrame, watch: list[str]) -> dict:
    voo_d = px["VOO"].pct_change(fill_method=None)
    voo_d = voo_d[voo_d.index >= SINCE]
    voo_m = _monthly(px[["VOO"]])["VOO"].pct_change(fill_method=None)
    voo_m = voo_m[voo_m.index >= SINCE]
    stocks = [t for t in px.columns if t != "VOO"]
    wl = [t for t in watch if t in px.columns and t != "VOO"]
    rows = [("voo", "VOO (buy and hold)", "-", stats(voo_d, voo_d, 252))]
    for key, name, top in (("momentum5", "Momentum top 5 (the momentum bot)", 5), ("momentum20", "Momentum top 20", 20)):
        rows.append((key, name, "watchlist", stats(momentum(px[wl], None, top), voo_m, 12)))
        rows.append((key, name, "S&P 500 at the time", stats(momentum(px[stocks], member, top), voo_m, 12)))
    for key, name in (("hold", "Equal-weight buy and hold"), ("trend200", "Above 200-day average"),
                      ("golden", "Golden cross (50 > 200 day)")):
        rows.append((key, name, "watchlist", stats(daily_weights_strategy(px[wl], None, key), voo_d, 252)))
        rows.append((key, name, "S&P 500 at the time", stats(daily_weights_strategy(px[stocks], member, key), voo_d, 252)))
    return {"rows": [{"key": k, "name": n, "universe": u, **s} for k, n, u, s in rows]}


def coverage(px: pd.DataFrame, member: pd.DataFrame) -> dict:
    m = member.resample("ME").last()
    m = m[m.index >= SINCE].astype(bool)
    have = pd.DataFrame({t: px[t].resample("ME").last().reindex(m.index).notna() if t in px.columns
                         else pd.Series(False, index=m.index) for t in m.columns})
    total = int(m.values.sum())
    priced = int((m & have).values.sum())
    missing = sorted(t for t in m.columns if m[t].any() and not have[t].any())
    return {"member_months": total, "priced": priced, "share": round(priced / total, 4) if total else None,
            "tickers": int(m.any().sum()), "never_priced": missing}


def markdown(out: dict) -> str:
    cov = out["coverage"]
    lines = [f"## Broad-list backtest · {out['generated_at']}", "",
             f"S&P 500 membership rebuilt for each month since {SINCE[:4]}: {cov['tickers']} stocks were members at some point; "
             f"{cov['share']:.0%} of member-months could be priced ({len(cov['never_priced'])} stocks Yahoo no longer has).", "",
             "| Strategy | Universe | $10k became | CAGR | vs VOO / yr | Max drawdown | Sharpe | Years beat VOO |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append(f"| {r['name']} | {r['universe']} | ${r['end']:,} | {r['cagr']:+.1%} | {r['vs_voo']:+.1%} | "
                     f"{r['max_dd']:.0%} | {r['sharpe']} | {r['years_beat_voo']} |")
    return "\n".join(lines) + "\n"


def main(out_dir: str = "site/data") -> None:
    out_dir = Path(out_dir)
    watch = json.loads((out_dir / "watch.json").read_text())
    wl = [i["ticker"] for i in watch["items"] if i["ticker"] != "BTC-USD"]
    cur, ch, asof = fetch_wiki()
    current = [yahoo(s) for s in cur["Symbol"]]
    changes = parse_changes(ch)
    extra = later_additions(cur, changes, asof)
    if extra:
        print(f"{len(extra)} additions after {asof} taken from 'Date added' (their removed stocks are unknown)", flush=True)
    changes = sorted(changes + extra, key=lambda t: t[0], reverse=True)
    dates = pd.date_range(LOOKBACK_FROM, pd.Timestamp.today(), freq="D")
    member = membership(current, changes, dates)
    tickers = sorted(set(member.columns) | set(wl) | {"VOO"})
    print(f"{len(current)} current members, {len(changes)} changes, {len(tickers)} tickers to download", flush=True)
    px = download(tickers).dropna(axis=1, how="all")
    out = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "since": SINCE,
           **run_all(px, member, wl), "coverage": coverage(px, member)}
    (out_dir / "lab_broad.json").write_text(json.dumps(out, indent=1))
    md = markdown(out)
    (out_dir / "lab_broad.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main(*sys.argv[1:])
