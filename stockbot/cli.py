"""Command-line interface.

    python -m stockbot predict                 # VOO trend prediction
    python -m stockbot buy 10 135.50           # record an NVDA buy
    python -m stockbot sell 5 150 --date 2026-11-20
    python -m stockbot position                # NVDA holdings + live P&L
    python -m stockbot trades                  # trade history
    python -m stockbot report                  # both at once
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from stockbot import data, portfolio, predict


def _add_ledger(p):
    p.add_argument("--ledger", default=str(portfolio.DEFAULT_LEDGER), help="trade ledger CSV (default: %(default)s)")


def _current_price(ticker: str, override: float | None) -> float | None:
    if override is not None:
        return override
    try:
        return data.latest_price(ticker)
    except data.DataError as exc:
        print(f"(could not fetch live {ticker} price: {exc}; pass --price to value the position)", file=sys.stderr)
        return None


def cmd_predict(a) -> int:
    df = data.get_history(a.ticker, a.csv, a.period)
    print(predict.format_prediction(predict.predict(df, a.ticker, a.horizon, backtest=not a.no_backtest)))
    return 0


def cmd_trade(a) -> int:
    t = portfolio.Ledger(a.ledger).record(a.side, a.ticker, a.shares, a.price, a.date, a.fees, a.note)
    print(f"Recorded {t.side} {t.shares:g} {t.ticker} @ ${t.price:,.2f} on {t.date} (id {t.id})")
    return 0


def cmd_position(a) -> int:
    pos = portfolio.Ledger(a.ledger).position(a.ticker)
    price = _current_price(a.ticker, a.price) if pos.shares else None
    print(portfolio.format_position(pos, price))
    return 0


def cmd_trades(a) -> int:
    print(portfolio.format_trades(portfolio.Ledger(a.ledger).trades(a.ticker)))
    return 0


def cmd_delete(a) -> int:
    t = portfolio.Ledger(a.ledger).delete(a.id)
    print(f"Deleted {t.side} {t.shares:g} {t.ticker} @ ${t.price:,.2f} on {t.date}")
    return 0


def cmd_report(a) -> int:
    try:
        df = data.get_history(a.etf, a.csv)
        print(predict.format_prediction(predict.predict(df, a.etf, a.horizon)))
    except (data.DataError, ValueError) as exc:
        print(f"{a.etf} prediction unavailable: {exc}")
    print()
    a.ticker = a.stock
    return cmd_position(a)


def _strategy_lab(base, out, longs) -> None:
    """Backtest the strategy lab once per market day; other runs carry the last results forward."""
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from stockbot import lab, snapshot

    today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    prev = base / "lab.json"
    try:
        old_text = prev.read_text() if prev.exists() else ""
        old = json.loads(old_text) if old_text else None
    except ValueError:
        old_text, old = "", None
    if old and old.get("date") == today:
        (out / "lab.json").write_text(old_text)
        return
    try:
        intra = {}
        for t in longs:
            if t == "BTC-USD":
                continue
            try:
                intra[t] = data.fetch_intraday(t)
            except data.DataError:
                pass
        res = lab.build(longs, intra, today)
        (out / "lab.json").write_text(snapshot.dumps(res))
        s = res.get("summary") or {}
        print(f"strategy lab: {s.get('up', 0)}/{s.get('tested', 0)} strategies up, {s.get('beat_voo', 0)} beat VOO")
    except Exception as exc:  # the lab must never stop the bot's refresh
        print(f"strategy lab skipped: {exc}")
        if old_text:
            (out / "lab.json").write_text(old_text)


def cmd_snapshot(a) -> int:
    from pathlib import Path

    from stockbot import crypto, snapshot

    # Hard stop: stocks refresh only while the US market is open (and just after the close, to record
    # closing prices). Outside those hours only crypto, which trades around the clock, is updated.
    if a.mode == "crypto" or (a.mode == "auto" and not crypto.market_open_now()):
        out = Path(a.out)
        base = Path(a.base) if Path(a.base).exists() else out
        done = crypto.refresh(base, out)
        print(f"market closed: crypto-only refresh ({', '.join(done) or 'nothing updated'}); stocks left at the close")
        return 0

    etf_df = data.completed_sessions(data.get_history(a.etf, a.etf_csv))
    stock_df = data.completed_sessions(data.get_history(a.stock, a.stock_csv, period="2y"))
    snap = snapshot.build(a.etf, etf_df, a.stock, stock_df, backtest=not a.no_backtest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(snapshot.dumps(snap))
    history_path = out / "runs.json"
    try:
        history = json.loads(history_path.read_text()) if history_path.exists() else []
    except ValueError:
        history = []

    tickers = [t.strip().upper() for t in a.watch.split(",") if t.strip()]
    tickers += [t.strip().upper() for t in (a.extra or "").split(",") if t.strip() and t.strip().upper() not in tickers]
    histories, longs, failed = {}, {}, []
    for t in tickers:
        if not t.replace("-", "").replace(".", "").isalnum() or len(t) > 10:
            failed.append(t)
            continue
        try:
            full = data.completed_sessions(data.fetch_history(t, period="max"))
            longs[t] = full
            histories[t] = full[full.index > full.index[-1] - pd.DateOffset(years=10)]
        except data.DataError:
            failed.append(t)
    watch = snapshot.build_watch(histories, snapshot.DEFAULT_WATCH, failed)
    (out / "watch.json").write_text(snapshot.dumps(watch))
    (out / "long.json").write_text(snapshot.dumps(snapshot.build_long(longs)))
    _strategy_lab(Path(a.base), out, longs)

    hourly = {}
    for t in [a.etf.upper(), a.stock.upper(), *histories]:
        if t in hourly:
            continue
        try:
            hourly[t] = data.fetch_hourly(t)
        except data.DataError:
            pass
    (out / "week.json").write_text(snapshot.dumps(snapshot.build_week(hourly)))

    minutes = {}
    for t in hourly:
        try:
            minutes[t] = data.fetch_minutes(t)
        except data.DataError:
            pass
    (out / "minute.json").write_text(snapshot.dumps(snapshot.build_minutes(minutes)))

    # Evidence-based odds, the ML forecasts, swing setups, options read and the bot's track record.
    # Runs before the report so every screen shows the same tested odds.
    from stockbot import analysis

    history.sort(key=lambda r: r.get("date", ""), reverse=True)
    live_px = {t: float(m["Close"].iloc[-1]) for t, m in minutes.items() if len(m)}
    ml_hist = {t: df[df.index > df.index[-1] - pd.DateOffset(years=25)] for t, df in longs.items()}
    daily = dict(histories)
    daily.setdefault(a.etf.upper(), etf_df)
    ana = analysis.build(daily, live_px, with_options=not a.no_options, runs=history, long_histories=ml_hist)
    snapshot.apply_ml(snap, ana)
    (out / "latest.json").write_text(snapshot.dumps(snap))

    # The bot's memory (one entry per market day) and its status report.
    from stockbot import report

    run = report.memory_entry(snapshot.run_summary(snap), watch)
    (out / "run.json").write_text(snapshot.dumps(run))
    sp = None
    try:
        idx = data.fetch_history("^GSPC", period="10y")
        extra = {}
        for t in ["^VIX", "RSP", "SPY", *report.SECTORS]:
            try:
                extra[t] = data.fetch_history(t, period="1y")
            except data.DataError:
                pass
        sp = report.sp500_analysis(idx, extra.get("^VIX"), extra.get("RSP"), extra.get("SPY"),
                                   {t: extra[t] for t in report.SECTORS if t in extra})
    except data.DataError as exc:
        print(f"S&P 500 analysis skipped: {exc}")
    status = report.build(snap, watch, daily, minutes, history, snapshot.DEFAULT_WATCH, sp)
    (out / "report.json").write_text(snapshot.dumps(status))

    ana["generated_at"] = status["generated_at"]
    (out / "analysis.json").write_text(snapshot.dumps(ana))
    reports_path = out / "reports.json"
    try:
        reports = json.loads(reports_path.read_text()) if reports_path.exists() else []
    except ValueError:
        reports = []
    reports_path.write_text(snapshot.dumps(report.archive(reports, status)))
    # log today's month-ahead ML calls so they can be graded once the month has passed
    run["ml"] = {t: {k[0]: v["p"] for k, v in s["ml"].items()} for t, s in ana["stocks"].items() if s.get("ml")}
    (out / "run.json").write_text(snapshot.dumps(run))
    history = [r for r in history if r.get("date") != run["date"]] + [run]
    history.sort(key=lambda r: r["date"], reverse=True)
    history_path.write_text(snapshot.dumps(history[:120]))
    # The practice account trades on these odds (pretend money; stocks only while the market is open).
    from stockbot import paper

    prev = Path(a.base) / "paper.json"
    acct = paper.run(prev if prev.exists() else out / "paper.json", out, watch,
                     json.loads((out / "minute.json").read_text()), ana)
    p = snap["etf"]["prediction"]
    print(f"{snap['etf']['ticker']} {p['signal']} ({p['trend']}, P(up 20d)={p['prob_up']:.1%}) | "
          f"{snap['stock']['ticker']} ${snap['stock']['quote']['close']:,.2f} {snap['stock']['trend']}")
    print(f"watchlist: {len(watch['items'])} scanned" + (f", not found: {', '.join(failed)}" if failed else ""))
    print(f"hourly 5-day bars: {len(hourly)} stocks · 5-minute bars: {len(minutes)} stocks")
    print(f"report: {status['headline']}")
    if acct:
        st = acct["stats"]
        print(f"practice account: ${st['equity']:,.0f} ({st['ret']:+.2%}; VOO {st['bench_ret']:+.2%}), {st['n_pos']} positions")
    print(f"wrote latest.json, run.json, runs.json, watch.json, week.json, minute.json, report.json, reports.json, analysis.json, long.json and paper.json to {out} (market date {snap['etf']['quote']['as_of']})")
    return 0


def cmd_pilot(a) -> int:
    from pathlib import Path

    from stockbot import pilot

    if a.action == "brief":
        print(pilot.brief(Path(a.base)))
        return 0
    if a.action == "template":
        print(json.dumps(pilot.TEMPLATE, indent=1))
        return 0
    if not a.file:
        print("error: give the decision file to check", file=sys.stderr)
        return 1
    ok, msg = pilot.check(Path(a.file), Path(a.base))
    print(msg)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stockbot", description="VOO trend predictor and NVDA position tracker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="predict the trend of an ETF/stock (default VOO)")
    p.add_argument("ticker", nargs="?", default="VOO")
    p.add_argument("--horizon", type=int, default=20, help="prediction horizon in trading days (default 20)")
    p.add_argument("--period", default="10y", help="history to download (default 10y)")
    p.add_argument("--csv", help="use a local CSV (Date, Close) instead of downloading")
    p.add_argument("--no-backtest", action="store_true", help="skip the walk-forward backtest")
    p.set_defaults(func=cmd_predict)

    for side in ("buy", "sell"):
        p = sub.add_parser(side, help=f"record a {side} (default ticker NVDA)")
        p.add_argument("shares", type=float)
        p.add_argument("price", type=float, help="price per share")
        p.add_argument("--ticker", default="NVDA")
        p.add_argument("--date", help="YYYY-MM-DD (default today)")
        p.add_argument("--fees", type=float, default=0.0)
        p.add_argument("--note", default="")
        _add_ledger(p)
        p.set_defaults(func=cmd_trade, side=side)

    p = sub.add_parser("position", help="show holdings, cost basis and P&L (default NVDA)")
    p.add_argument("ticker", nargs="?", default="NVDA")
    p.add_argument("--price", type=float, help="value at this price instead of fetching it")
    _add_ledger(p)
    p.set_defaults(func=cmd_position)

    p = sub.add_parser("trades", help="list recorded trades")
    p.add_argument("ticker", nargs="?")
    _add_ledger(p)
    p.set_defaults(func=cmd_trades)

    p = sub.add_parser("delete", help="delete a trade by id (fix a mistake)")
    p.add_argument("id")
    _add_ledger(p)
    p.set_defaults(func=cmd_delete)

    p = sub.add_parser("report", help="VOO prediction + NVDA position in one view")
    p.add_argument("--etf", default="VOO")
    p.add_argument("--stock", default="NVDA")
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--csv", help="local CSV for the ETF instead of downloading")
    p.add_argument("--price", type=float, help="stock price override")
    _add_ledger(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("snapshot", help="write the JSON the phone dashboard displays")
    p.add_argument("--etf", default="VOO")
    p.add_argument("--stock", default="NVDA")
    p.add_argument("--out", default="data/snapshot", help="output directory (default %(default)s)")
    p.add_argument("--etf-csv", help="local CSV for the ETF instead of downloading")
    p.add_argument("--stock-csv", help="local CSV for the stock instead of downloading")
    p.add_argument("--no-backtest", action="store_true")
    p.add_argument("--watch", default=",".join(__import__("stockbot.snapshot", fromlist=["x"]).DEFAULT_WATCH),
                   help="comma-separated watchlist tickers (default: built-in list of 16)")
    p.add_argument("--extra", default="", help="extra comma-separated tickers people added in the app")
    p.add_argument("--no-options", action="store_true", help="skip the options-market read (faster)")
    p.add_argument("--mode", choices=("auto", "full", "crypto"), default="auto",
                   help="auto (default): full refresh while the US market is open, crypto-only otherwise")
    p.add_argument("--base", default="site/data", help="last published data, used by crypto-only refreshes")
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("pilot", help="Claude's paper account: briefing, decision template, decision-file check")
    p.add_argument("action", choices=("brief", "template", "check"))
    p.add_argument("file", nargs="?", help="decision file to check (pilot/inbox/YYYY-MM-DD_HHMM.json)")
    p.add_argument("--base", default="site/data", help="published data to read (default %(default)s)")
    p.set_defaults(func=cmd_pilot)

    p = sub.add_parser("broker", help="copy the Claude account into Alpaca (off unless BROKER_ENABLED=1)")
    p.add_argument("--base", default="site/data", help="published data to read (default %(default)s)")
    p.set_defaults(func=lambda a: __import__("stockbot.broker", fromlist=["x"]).run(__import__("pathlib").Path(a.base)))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (data.DataError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
