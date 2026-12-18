import numpy as np
import pandas as pd
import pytest

from stockbot import cli, portfolio, predict


def synthetic_prices(n=1500, drift=0.0004, seed=0):
    rng = np.random.default_rng(seed)
    close = 300 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(n)))
    idx = pd.bdate_range("2020-01-01", periods=n)
    o = close * (1 + 0.003 * rng.standard_normal(n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, close) * 1.004, "Low": np.minimum(o, close) * 0.996,
                         "Close": close, "Volume": 1e6}, index=idx)


def test_prediction_runs_and_is_sane():
    p = predict.predict(synthetic_prices(), "VOO", horizon=20)
    assert 0 <= p.prob_up <= 1
    assert p.signal in {"BULLISH", "BEARISH", "NEUTRAL"}
    assert -5 <= p.trend_score <= 5
    assert p.backtest and p.backtest.n_predictions > 100
    assert "VOO trend prediction" in predict.format_prediction(p)


def test_strong_uptrend_reads_as_uptrend():
    idx = pd.bdate_range("2020-01-01", periods=600)
    df = pd.DataFrame({"Close": 100 * np.exp(np.linspace(0, 1, 600)), "Volume": 1.0}, index=idx)
    p = predict.predict(df, backtest=False)
    assert p.trend == "Uptrend" and p.trend_score == 5


def test_too_little_history():
    with pytest.raises(ValueError):
        predict.predict(synthetic_prices(n=100))


def test_fifo_cost_basis_and_pnl(tmp_path):
    led = portfolio.Ledger(tmp_path / "t.csv")
    led.record("buy", "nvda", 10, 100, "2026-01-02")
    led.record("buy", "NVDA", 10, 200, "2026-02-02", fees=10)
    led.record("sell", "NVDA", 15, 300, "2026-03-02", fees=5)
    pos = led.position("NVDA")
    assert pos.shares == pytest.approx(5)
    assert pos.avg_cost == pytest.approx(201)              # remaining lot from 2nd buy incl. fee
    # cost of 15 sold = 10*100 + 5*201 = 2005; proceeds = 4500 - 5
    assert pos.realized_pnl == pytest.approx(4495 - 2005)


def test_cannot_oversell_including_backdated(tmp_path):
    led = portfolio.Ledger(tmp_path / "t.csv")
    led.record("buy", "NVDA", 5, 100, "2026-02-01")
    with pytest.raises(ValueError):
        led.record("sell", "NVDA", 6, 120, "2026-03-01")
    with pytest.raises(ValueError):  # sell dated before the buy
        led.record("sell", "NVDA", 1, 120, "2026-01-01")
    assert len(led.trades()) == 1


def test_delete_cannot_orphan_a_sell(tmp_path):
    led = portfolio.Ledger(tmp_path / "t.csv")
    b = led.record("buy", "NVDA", 5, 100, "2026-02-01")
    s = led.record("sell", "NVDA", 5, 120, "2026-03-01")
    with pytest.raises(ValueError):
        led.delete(b.id)
    led.delete(s.id)
    led.delete(b.id)
    assert led.trades() == []


def test_cli_end_to_end(tmp_path, capsys):
    ledger = str(tmp_path / "t.csv")
    csv = tmp_path / "voo.csv"
    synthetic_prices().rename_axis("Date").to_csv(csv)
    assert cli.main(["buy", "4", "150", "--date", "2026-10-01", "--ledger", ledger]) == 0
    assert cli.main(["sell", "1", "180", "--date", "2026-11-01", "--ledger", ledger]) == 0
    assert cli.main(["sell", "10", "180", "--ledger", ledger]) == 1  # oversell -> error, no crash
    assert cli.main(["report", "--csv", str(csv), "--price", "200", "--ledger", ledger]) == 0
    out = capsys.readouterr().out
    assert "VOO trend prediction" in out
    assert "Shares held:       3" in out and "Realized P&L:      $+30.00" in out


def test_snapshot_shape_and_json():
    import json
    from stockbot import snapshot
    snap = snapshot.build("VOO", synthetic_prices(), "NVDA", synthetic_prices(seed=1), backtest=False)
    text = snapshot.dumps(snap)
    assert "NaN" not in text and len(text) < 256 * 1024  # must fit one dashboard db document
    back = json.loads(text)
    assert [h["horizon"] for h in back["etf"]["horizons"]] == [5, 20, 60]
    assert len(back["etf"]["series"]) == snapshot.SERIES_DAYS
    assert snapshot.run_summary(back)["signal"] in {"BULLISH", "BEARISH", "NEUTRAL"}


def test_watch_build():
    from stockbot import snapshot
    w = snapshot.build_watch({"AAA": synthetic_prices(), "TINY": synthetic_prices(n=10)}, {"AAA": "Alpha"}, ["BAD"])
    assert [i["ticker"] for i in w["items"]] == ["AAA"]  # too-short history skipped
    item = w["items"][0]
    assert item["name"] == "Alpha" and len(item["c"]) == len(item["d"]) == len(item["o"]) == snapshot.SERIES_DAYS
    assert all(l <= min(o, c) and h >= max(o, c) for o, h, l, c in zip(item["o"], item["h"], item["l"], item["c"]))
    assert w["failed"] == ["BAD"] and "NaN" not in snapshot.dumps(w)


def test_completed_sessions_drops_partial_day():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from stockbot import data
    df = synthetic_prices(n=5)
    last = df.index[-1]
    ny = ZoneInfo("America/New_York")
    assert len(data.completed_sessions(df, datetime(last.year, last.month, last.day, 11, 0, tzinfo=ny))) == 4
    assert len(data.completed_sessions(df, datetime(last.year, last.month, last.day, 17, 0, tzinfo=ny))) == 5


def test_watch_fits_one_document():
    from stockbot import snapshot
    hist = {f"T{i}": synthetic_prices(seed=i) for i in range(40)}
    assert len(snapshot.dumps(snapshot.build_watch(hist))) < 256 * 1024


def test_build_week():
    from stockbot import snapshot
    idx = pd.date_range("2026-11-24 09:30", periods=14, freq="h")
    df = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 1.0}, index=idx)
    w = snapshot.build_week({"abc": df, "one": df.iloc[:1]})
    assert list(w["items"]) == ["ABC"] and w["items"]["ABC"]["t"][0] == "2026-11-24 09:30"


def test_status_report_patterns_and_memory():
    from stockbot import report, snapshot
    up = synthetic_prices(n=400, drift=0.002, seed=3)
    down = synthetic_prices(n=400, drift=-0.002, seed=4)
    assert report.classify(up)["pattern"] in {"near_high", "strong_up", "pullback"}
    assert report.classify(down)["pattern"] in {"downtrend", "bounce", "sideways"}
    snap = snapshot.build("VOO", up, "NVDA", down, backtest=False)
    watch = snapshot.build_watch({"VOO": up, "DDD": down})
    prior = report.memory_entry({"date": "2000-01-01", "signal": "BEARISH"}, watch)
    prior["stocks"]["DDD"]["s"] = 5  # pretend it was rising last time
    r = report.build(snap, watch, {"VOO": up, "DDD": down}, {}, [prior])
    titles = [s["title"] for s in r["sections"]]
    assert "Trend patterns" in titles and any(t.startswith("What changed") for t in titles)
    changed = next(s for s in r["sections"] if s["title"].startswith("What changed"))
    assert any("DDD flipped from Rising" in i["text"] for i in changed["items"])
    assert r["headline"].endswith(".")


def test_sp500_analysis_and_archive():
    from stockbot import report
    idx = synthetic_prices(n=600, drift=0.0008, seed=9)
    sec = {"XLK": synthetic_prices(n=300, drift=0.002, seed=1), "XLU": synthetic_prices(n=300, drift=-0.001, seed=2),
           "XLP": synthetic_prices(n=300, seed=5), "XLY": synthetic_prices(n=300, drift=0.001, seed=6)}
    a = report.sp500_analysis(idx, None, synthetic_prices(n=300, seed=7), synthetic_prices(n=300, seed=8), sec)
    assert a["tone"] in {"up", "down", "mid"} and a["lines"] and a["sectors"][0]["month"] >= a["sectors"][-1]["month"]
    assert any("sectors this month" in l["text"] for l in a["lines"])
    r1 = {"as_of": "2026-12-01 1:50 PM", "headline": "a"}
    r2 = {"as_of": "2026-12-01 4:15 PM", "headline": "b"}
    r3 = {"as_of": "2026-12-02 10:00 AM", "headline": "c"}
    arch = report.archive(report.archive(report.archive([], r1), r2), r3)
    assert [r["day"] for r in arch] == ["2026-12-02", "2026-12-01"] and arch[1]["headline"] == "b"


def test_analysis_odds_swing_and_learning():
    from stockbot import analysis
    up = synthetic_prices(n=900, drift=0.001, seed=11)
    o = analysis.setup_odds(up)
    assert o and o["n"] >= 10 and 0 <= o["p_up"] <= 1 and o["p10"] <= o["median"] <= o["p90"]
    lt = analysis.long_term(up)
    assert lt["samples"] > 0 and lt["max_drawdown"] <= 0 and lt["rating"] in {"Strong record", "Mixed record", "Weak record"}
    sw = analysis.swing(up)
    assert "setup" in sw
    tr = analysis.track_record({"A": up, "B": synthetic_prices(n=900, drift=-0.0005, seed=12)})
    assert tr["n"] > 50 and 0 <= tr["hit"] <= 1
    # learning: odds that ran too high get pulled toward what actually happened
    buckets = [{"range": "65–75%", "said": 0.7, "happened": 0.5, "n": 300}]
    assert analysis.calibrate(0.7, buckets) < 0.6 and analysis.calibrate(0.3, buckets) == 0.3
    assert analysis.shrink(0.9, 0, 0.6) == 0.6  # no evidence -> base rate


def test_build_long_bars_and_returns():
    from stockbot import snapshot
    df = synthetic_prices(n=1500)
    out = snapshot.build_long({"abc": df})["items"]["ABC"]
    assert out["ret"]["1M"] is not None and out["ret"]["20Y"] is None  # not enough history for 20 years
    assert len(out["m"]["t"]) == len(out["m"]["c"]) > 60 and len(out["w"]["c"]) > 200
    assert out["w"]["t"][-1] == df.index[-1].strftime("%Y-%m-%d")


def test_ml_pooled_forecast():
    import numpy as np
    import pandas as pd

    from stockbot import analysis, ml

    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2014-01-01", periods=1600)
    hist = {}
    for t, drift in (("VOO", .0004), ("AAA", .0006), ("BBB", -.0001)):
        c = 100 * np.exp(np.cumsum(rng.normal(drift, .012, len(idx))))
        hist[t] = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * .99, "Close": c, "Volume": 1e6}, index=idx)
    per, summ = ml.build(hist, hist["VOO"], {t: analysis.per_year(d) for t, d in hist.items()})
    assert set(per) == {"VOO", "AAA", "BBB"}
    m = per["AAA"]["month"]
    assert 0 < m["p"] < 1 and m["h"] in (21, 22) and m["n"] > 100
    assert summ["month"]["overall"]["n"] > 300 and per["AAA"]["week"]["h"] == 5
    assert abs(sum(summ["month"]["weights"].values()) - 1) < 1e-6 and summ["month"]["curve"]
    runs = [{"date": idx[100].strftime("%Y-%m-%d"), "ml": {"AAA": {"m": .7, "w": .6}}}]
    rec = ml.live_record(runs, hist, {"AAA": 252})
    assert rec["m"]["n"] == 1 and rec["w"]["n"] == 1


def test_live_features_match_full_recalculation():
    """The phone rebuilds signals from running totals; they must equal a full recalculation."""
    import numpy as np
    import pandas as pd

    from stockbot import ml
    from stockbot.analysis import pattern_series

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", periods=900)
    mk = 100 * np.exp(np.cumsum(rng.normal(.0004, .01, len(idx))))
    st_ = 50 * np.exp(np.cumsum(rng.normal(.0006, .02, len(idx))))
    frame = lambda c: pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0}, index=idx)
    market, stock = frame(mk), frame(st_)
    for cut in (0, 3, 40):
        full, mfull = stock.iloc[:len(idx) - cut], market.iloc[:len(idx) - cut]
        st = ml.live_state(full.iloc[:-1], mfull.iloc[:-1])
        f, pat = ml.live_features(st, float(full["Close"].iloc[-1]), float(mfull["Close"].iloc[-1]))
        feat, cols = ml.features(full, mfull)
        assert max(abs(f[c] - feat[c].iloc[-1]) for c in cols) < 1e-9
        assert pat == pattern_series(full).iloc[-1]


def test_market_hours_hard_stop():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from stockbot.crypto import market_open_now

    et = ZoneInfo("America/New_York")
    at = lambda d, h, m: datetime(2026, 12, d, h, m, tzinfo=et)
    assert not market_open_now(at(2, 9, 29))   # Wednesday before the open
    assert market_open_now(at(2, 9, 30))       # the opening bell
    assert market_open_now(at(2, 16, 19))      # last run records the close
    assert not market_open_now(at(2, 16, 31))  # hard stop
    assert not market_open_now(at(5, 12, 0))   # Saturday


def test_paper_account_rules():
    from datetime import datetime
    from stockbot import paper

    ET = paper.ET
    open_ = datetime(2026, 12, 2, 10, 0, tzinfo=ET)
    day = "2026-12-02"
    od = {t: (0.80 - i * 0.005, 0.60) for i, t in enumerate(["VOO", "NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "JPM", "COST", "BTC-USD"])}
    q = {t: (100.0, day, "10:00") for t in od}

    # closed market: no account yet, nothing traded
    assert paper.step(None, q, od, datetime(2026, 12, 2, 8, 0, tzinfo=ET)) is None
    s = paper.step(None, q, od, open_)
    assert s["stats"]["n_pos"] == 7 and abs(s["cash"] - 3_000) < 100  # 6 x 15% + 7% in, 3% cash
    assert set(s["positions"]) == set(list(od)[:7])  # strongest 1-year odds first
    assert abs(s["stats"]["equity"] - 100_000) < 100  # only slippage lost

    # a 10% drop triggers the stop-loss and benches the stock; the free slot goes to the next in line
    q2 = dict(q, NVDA=(89.0, day, "11:00"))
    s = paper.step(s, q2, od, datetime(2026, 12, 2, 11, 0, tzinfo=ET))
    assert "NVDA" not in s["positions"] and s["benched"]["NVDA"] > day
    stop = next(x for x in s["trades"] if x["t"] == "NVDA" and x["side"] == "sell")
    assert stop["why"] == "stop" and stop["pl"] < 0 and "TSLA" in s["positions"]

    # down more than 3% on the day: no new buys
    capped = paper.step(dict(s, day={"date": day, "start": 110_000}), q2, od, datetime(2026, 12, 2, 11, 5, tzinfo=ET))
    assert capped["capped"] and not any(x["side"] == "buy" and x["at"] == "2026-12-02 11:05" for x in capped["trades"])

    # odds falling under the sell line closes the position
    od2 = dict(od, AAPL=(0.65, 0.60))
    s = paper.step(s, q2, od2, datetime(2026, 12, 2, 11, 15, tzinfo=ET))
    assert "AAPL" not in s["positions"]
    assert next(x for x in s["trades"] if x["t"] == "AAPL")["why"] == "odds"

    # after the close: stock prices can't trade; crypto still can
    late = datetime(2026, 12, 2, 20, 0, tzinfo=ET)
    crash = {t: (50.0, day, "15:55") for t in od}
    s = paper.step(s, crash, od, late)
    assert all(x["t"] == "BTC-USD" or x["at"] < "2026-12-02 20:00" for x in s["trades"])

    # a new day resets the daily cap and records one equity point per day
    s = paper.step(s, {t: (100.0, "2026-12-03", "10:00") for t in od}, od, datetime(2026, 12, 3, 10, 0, tzinfo=ET))
    assert [e["d"] for e in s["equity"]] == ["2026-12-02", "2026-12-03"]
    assert s["day"]["date"] == "2026-12-03" and not s["capped"]


def test_paper_stops_fit_each_stocks_swings():
    from datetime import datetime
    from stockbot import paper

    ET = paper.ET
    day = "2026-12-02"
    # calm stock (1% daily range), wild stock (5%), and one with no range data
    def bars(rng):
        return {"h": [100 + rng / 2] * 20, "l": [100 - rng / 2] * 20, "c": [100.0] * 20}
    watch = {"items": [{"ticker": "CALM", **bars(1.0)}, {"ticker": "WILD", **bars(5.0)}]}
    vol = paper.atr_pct(watch)
    assert abs(vol["CALM"] - 0.01) < 1e-9 and abs(vol["WILD"] - 0.05) < 1e-9
    assert paper.stop_width("CALM", vol) == 0.06    # 2.5% floored at 6%
    assert paper.stop_width("WILD", vol) == 0.125   # 2.5 x 5%
    assert paper.stop_width("NONE", vol) == 0.10    # no data: the old 10%
    assert paper.stop_width("HUGE", {"HUGE": 0.2}) == 0.20  # capped at 20%

    od = {"VOO": (0.80, 0.6), "CALM": (0.79, 0.6), "WILD": (0.78, 0.6)}
    q = {t: (100.0, day, "10:00") for t in od}
    s = paper.step(None, q, od, datetime(2026, 12, 2, 10, 0, tzinfo=ET), vol=vol)
    P = s["positions"]
    # the wild stock gets a smaller slice so its stop costs ~1.5% of the account; the calm one is capped at 15%
    assert abs(P["WILD"]["qty"] * P["WILD"]["px"] - 12_000) < 50
    assert abs(P["CALM"]["qty"] * P["CALM"]["px"] - 15_000) < 50
    assert abs(P["CALM"]["stop_px"] - 94.05) < 0.1 and abs(P["WILD"]["stop_px"] - 87.54) < 0.1

    # an 8% drop sells the calm stock but is normal noise for the wild one
    s = paper.step(s, dict(q, CALM=(92.0, day, "11:00"), WILD=(92.0, day, "11:00")), od,
                   datetime(2026, 12, 2, 11, 0, tzinfo=ET), vol=vol)
    assert "CALM" not in s["positions"] and "WILD" in s["positions"]
    assert next(x for x in s["trades"] if x["t"] == "CALM")["why"] == "stop"

    # after a run-up the trailing stop (1.5 x width) locks in a gain and is labelled "trail"
    s = paper.step(s, dict(q, WILD=(130.0, day, "12:00")), od, datetime(2026, 12, 2, 12, 0, tzinfo=ET), vol=vol)
    assert abs(s["positions"]["WILD"]["stop_px"] - 130 * (1 - 0.1875)) < 0.1
    s = paper.step(s, dict(q, WILD=(105.0, day, "13:00")), od, datetime(2026, 12, 2, 13, 0, tzinfo=ET), vol=vol)
    sell = next(x for x in s["trades"] if x["t"] == "WILD" and x["side"] == "sell")
    assert sell["why"] == "trail" and sell["pl"] > 0

    # positions opened under the old flat rule pick up a width on the next run
    old = {"qty": 1.0, "cost": 100.0, "px": 100.0, "peak": 100.0, "since": day}
    s2 = paper.step(dict(s, positions={"CALM": dict(old)}, benched={}), dict(q, CALM=(97.0, day, "14:00")), od,
                    datetime(2026, 12, 2, 14, 0, tzinfo=ET), vol=vol)
    assert s2["positions"]["CALM"]["stop_w"] == 0.06


def test_paper_blends_claudes_one_year_views():
    from datetime import datetime
    from stockbot import paper

    ET = paper.ET
    now = datetime(2026, 12, 14, 10, 0, tzinfo=ET)
    claude = {"views": {"AAA": {"y": 0.80, "d": "2026-12-14"}, "BBB": {"y": 0.45, "d": "2026-12-14"},
                        "OLD": {"y": 0.99, "d": "2026-12-01"}},
              "market": {"regime": "risk_off", "d": "2026-12-14"}}
    ai, regime = paper.ai_views(claude, now)
    assert ai == {"AAA": 0.80, "BBB": 0.45} and regime == "risk_off"  # stale views are ignored
    assert paper.ai_views({"market": {"regime": "risk_off", "d": "2026-12-01"}}, now) == ({}, None)

    day = "2026-12-14"
    od = {"VOO": (0.81, 0.6), "AAA": (0.76, 0.6), "BBB": (0.82, 0.6), "CCC": (0.77, 0.6)}
    q = {t: (100.0, day, "10:00") for t in od}
    s = paper.step(None, q, od, now, ai=ai, regime=None)
    P = s["positions"]
    # AAA: (76+80)/2 = 78% ranks first; BBB: (82+45)/2 = 63.5% is under the 70% line, so not bought
    assert "BBB" not in P and {"AAA", "VOO", "CCC"} <= set(P)
    assert s["trades"][-1]["t"] == "AAA" or any(x["t"] == "AAA" and "Claude 1Y 80%" in x["why"] for x in s["trades"])
    assert s["stats"]["ai_views"] == 2

    # risk-off: half-size buys
    r = paper.step(None, q, od, now, ai=ai, regime="risk_off")
    assert abs(r["positions"]["AAA"]["qty"] * 100 - 7_500) < 50

    # Claude turns bearish on a holding: the blend drops under 65% and it is sold
    s = paper.step(s, q, od, datetime(2026, 12, 14, 11, 0, tzinfo=ET), ai=dict(ai, AAA=0.50))
    assert "AAA" not in s["positions"] and next(x for x in s["trades"] if x["t"] == "AAA" and x["side"] == "sell")["why"] == "odds"


def test_pilot_records_market_read_and_one_year_views(tmp_path):
    import json
    from datetime import datetime
    from stockbot import paper, pilot

    ET = paper.ET
    now = datetime(2026, 12, 14, 10, 30, tzinfo=ET)
    q = {t: (100.0, "2026-12-14", "10:30") for t in ("VOO", "NVDA")}
    doc = {"at": "2026-12-14 10:25", "summary": "s", "orders": [],
           "market": {"regime": "risk_off", "summary": "Rates up, tech selling off."},
           "forecasts": [{"t": "VOO", "w": 0.5, "m": 0.55, "y": 0.66}, {"t": "NVDA", "y": 0.71}]}
    s = pilot.step(None, q, {}, now, [("2026-12-14_1025", doc)])
    assert s["market"]["regime"] == "risk_off" and s["market"]["d"] == "2026-12-14"
    assert s["views"] == {"VOO": {"y": 0.66, "d": "2026-12-14", "id": "2026-12-14_1025"},
                          "NVDA": {"y": 0.71, "d": "2026-12-14", "id": "2026-12-14_1025"}}
    assert paper.ai_views(s, now) == ({"VOO": 0.66, "NVDA": 0.71}, "risk_off")
    bad = tmp_path / "2026-12-14_1025.json"
    bad.write_text(json.dumps(dict(doc, market={"regime": "panic"})))
    ok, msg = pilot.check(bad, tmp_path)
    assert not ok and "regime" in msg


def test_paper_quotes_prefer_fresh_minutes():
    from stockbot import paper

    watch = {"items": [{"ticker": "VOO", "close": 600.0, "as_of": "2026-12-01", "c": [600.0] * 250}]}
    minute = {"items": {"VOO": {"t": ["2026-12-02 10:00", "2026-12-02 10:05"], "c": [610.0, 612.5]}}}
    q = paper.quotes(watch, minute)
    assert q["VOO"] == (612.5, "2026-12-02", "10:05")
    assert paper.above_200(watch, 612.5) and not paper.above_200(watch, 590.0)


def test_strategy_lab_backtests():
    import json

    import numpy as np
    import pandas as pd

    from stockbot import lab

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2012-01-02", "2026-11-30")

    def walk(drift):
        c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, len(idx))))
        return pd.DataFrame({"Open": c, "High": c * 1.005, "Low": c * 0.995, "Close": c, "Volume": 1e6}, index=idx)

    hist = {"VOO": walk(0.0004), "AAA": walk(0.0006), "BBB": walk(-0.0001), "CCC": walk(0.0003),
            "DDD": walk(0.0002), "EEE": walk(0.0005)}
    days = pd.bdate_range("2026-09-01", "2026-11-27")
    bars = []
    for d in days:
        t = pd.date_range(f"{d.date()} 09:30", f"{d.date()} 15:55", freq="5min")
        bars.append(pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(t)))), index=t))
    c = pd.concat(bars)
    five = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": 1e4})
    out = lab.build(hist, {"AAA": five, "BBB": five * 1.1}, "2026-11-30")
    json.loads(json.dumps(out, allow_nan=False))  # valid JSON for the browser
    rows = {r["key"]: r for r in out["daily"]["rows"]}
    assert {"voo", "hold", "trend200", "golden", "breakout", "macd", "rsi2", "bollinger", "dip3", "momentum", "dual"} <= set(rows)
    # buy and hold VOO matches the raw price change since the start date
    v = hist["VOO"]["Close"]
    v = v[v.index >= lab.SINCE]
    assert abs(rows["voo"]["end"] / 10_000 - v.iloc[-1] / v.iloc[0]) < 0.01
    assert all(len(r["curve"]) == len(out["daily"]["weeks"]) for r in rows.values())
    assert 0 <= rows["trend200"]["in_market"] <= 1 and rows["breakout"]["trades"] > 0
    assert out["summary"]["tested"] == len(rows) - 1
    assert out["intraday"] and len(out["intraday"]["rows"]) == 3 and out["intraday"]["stocks"] == 2
    # a position is only ever decided from data up to that day: shifting future prices changes nothing earlier
    pos = lab.sig_breakout(hist["AAA"])
    fut = hist["AAA"].copy()
    fut.iloc[-50:, :4] *= 3
    assert (lab.sig_breakout(fut).iloc[:-50] == pos.iloc[:-50]).all()


def test_momentum_practice_account():
    from datetime import datetime

    from stockbot import paper

    ET = paper.ET
    names = ["VOO", "NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "BTC-USD"]
    # VOO strongest ... BTC weakest over the past year (skipping the last month)
    watch = {"items": [{"ticker": t, "close": 100.0, "as_of": "2026-12-02",
                        "c": [100.0 / (1 + 0.1 * (len(names) - i))] * 10 + [100.0] * 250} for i, t in enumerate(names)]}
    sc = paper.momentum_scores(watch)
    assert max(sc, key=sc.get) == "VOO" and min(sc, key=sc.get) == "BTC-USD"
    q = {t: (100.0, "2026-12-02", "10:00") for t in names}
    assert paper.step_momentum(None, q, sc, datetime(2026, 12, 2, 8, 0, tzinfo=ET)) is None  # waits for the open
    s = paper.step_momentum(None, q, sc, datetime(2026, 12, 2, 10, 0, tzinfo=ET))
    top = sorted(sc, key=lambda t: -sc[t])[:5]
    assert set(s["positions"]) == set(top) and s["month"] == "2026-12"
    assert abs(s["stats"]["equity"] - 100_000) < 100 and s["cash"] < 100
    # same month: holds, no new trades
    n = len(s["trades"])
    s = paper.step_momentum(s, q, dict(sc, **{"BTC-USD": 9.9}), datetime(2026, 12, 15, 10, 0, tzinfo=ET))
    assert len(s["trades"]) == n
    # new month: Bitcoin jumps to #1, the weakest holding is sold and Bitcoin bought
    q2 = {t: (100.0, "2027-01-04", "10:00") for t in names}
    s = paper.step_momentum(s, q2, dict(sc, **{"BTC-USD": 9.9}), datetime(2027, 1, 4, 10, 0, tzinfo=ET))
    assert "BTC-USD" in s["positions"] and "AMZN" not in s["positions"] and len(s["positions"]) == 5 and s["month"] == "2027-01"
    assert any(x["side"] == "sell" and x["why"] == "left the top 5" for x in s["trades"])

    # mid-month stop-loss: a 12% drop sells (no range data -> 10% stop) and the stock is benched
    vol = {t: 0.01 for t in names}  # calm: 6% stops
    s = paper.step_momentum(s, q2, sc, datetime(2027, 1, 4, 10, 5, tzinfo=ET), vol)
    held = sorted(s["positions"])
    assert all(s["positions"][t]["stop_w"] == 0.10 for t in held)  # bought before vol was passed: default width
    victim = held[0]
    q3 = {t: (100.0, "2027-01-12", "10:00") for t in names}
    q3[victim] = (88.0, "2027-01-12", "10:00")
    s = paper.step_momentum(s, q3, sc, datetime(2027, 1, 12, 10, 0, tzinfo=ET), vol)
    assert victim not in s["positions"] and s["benched"][victim] == "2027-01-19"
    assert next(x for x in s["trades"] if x["t"] == victim)["why"] == "stop"
    # the cash goes straight into the next-strongest name not held (the stopped one is benched)
    assert len(s["positions"]) == 5 and victim not in s["positions"] and s["cash"] < 100
    assert any(x["side"] == "buy" and x["why"].startswith("replaces a stop") for x in s["trades"])
    # next month: the benched stock is eligible again
    q4 = {t: (100.0, "2027-02-01", "10:00") for t in names}
    s = paper.step_momentum(s, q4, dict(sc, **{"BTC-USD": 9.9}), datetime(2027, 2, 1, 10, 0, tzinfo=ET), vol)
    assert len(s["positions"]) == 5 and s["cash"] < 100 and not s["benched"]
    assert all(p["stop_w"] == 0.06 for t, p in s["positions"].items() if p["since"] == "2027-02-01")


def test_pilot_fills_claude_orders_under_the_limits(tmp_path):
    import json
    from datetime import datetime

    from stockbot import paper, pilot

    ET = paper.ET
    day = "2026-12-03"
    q = {t: (100.0, day, "12:10") for t in ("VOO", "NVDA", "MSFT", "AAPL", "BTC-USD")}
    odds = {t: {"w": 0.56, "m": 0.61, "y": 0.8} for t in q}
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "2026-12-03_1210.json").write_text(json.dumps({
        "at": "2026-12-03 12:10", "summary": "test",
        "orders": [
            {"side": "buy", "t": "NVDA", "weight": 0.10, "p_up": 0.62, "stop": 0.08, "target": 0.1, "thesis": "a"},
            {"side": "buy", "t": "MSFT", "weight": 0.40, "p_up": 0.6, "thesis": "capped at 15%"},
            {"side": "buy", "t": "AAPL", "weight": 0.10, "p_up": 0.6, "seen_px": 90.0, "thesis": "ran up 11%"},
            {"side": "buy", "t": "XYZ", "weight": 0.10, "p_up": 0.6, "thesis": "no price"},
            {"side": "sell", "t": "AAPL", "why": "not held"},
        ],
        "forecasts": [{"t": "VOO", "w": 0.55, "m": 0.6}, {"t": "NVDA", "w": 0.4}],
    }))
    # closed market: nothing opens, the order waits
    assert pilot.step(None, q, odds, datetime(2026, 12, 3, 8, 0, tzinfo=ET), pilot.read_inbox(inbox)) is None
    s = pilot.step(None, q, odds, datetime(2026, 12, 3, 12, 15, tzinfo=ET), pilot.read_inbox(inbox))
    P = s["positions"]
    assert set(P) == {"NVDA", "MSFT"}
    assert abs(P["NVDA"]["qty"] * P["NVDA"]["px"] - 10_000) < 20 and abs(P["NVDA"]["stop_px"] - 92.0) < 0.1
    assert abs(P["MSFT"]["qty"] * P["MSFT"]["px"] - 15_000) < 30  # weight capped at the 15% limit
    res = {r["t"] + r["side"]: r["result"] for r in s["journal"][0]["results"]}
    assert res["AAPLbuy"].startswith("skipped: price ran up") and res["XYZbuy"].startswith("skipped: no price")
    assert res["AAPLsell"] == "skipped: not held" and "2026-12-03_1210" in s["files_done"]
    assert len(s["forecasts"]) == 3 and {f["pm"] for f in s["forecasts"] if f["t"] == "VOO"} == {0.56, 0.61}

    # running again does not refill; the stop-loss sells NVDA and records the entry thesis for review
    s = pilot.step(s, dict(q, NVDA=(91.0, day, "13:00")), odds, datetime(2026, 12, 3, 13, 0, tzinfo=ET), pilot.read_inbox(inbox))
    assert "NVDA" not in s["positions"] and "MSFT" in s["positions"]
    sold = s["trades"][0]
    assert sold["side"] == "sell" and sold["entry"] == "2026-12-03_1210#0" and sold["thesis"] == "a" and sold["pl"] < 0
    assert sum(1 for x in s["trades"] if x["side"] == "buy") == 2

    # forecasts are graded once their horizon has passed, next to the model's
    d = ["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"]
    watch = {"items": [{"ticker": "VOO", "d": d, "c": [100, 101, 102, 103, 104, 105]},
                       {"ticker": "NVDA", "d": d, "c": [100, 99, 98, 97, 96, 95]}]}
    pilot.grade(s, watch)
    assert {(g["t"], g["up"]) for g in s["graded"]} == {("VOO", True), ("NVDA", False)}
    assert [f["t"] for f in s["forecasts"]] == ["VOO"]  # the 1-month call is still open
    w = s["score"]["w"]
    assert w["n"] == 2 and w["claude"]["brier"] == round(((0.55 - 1) ** 2 + 0.4 ** 2) / 2, 4) and w["model"]["n"] == 2

    # a decision file that expires while the market is closed
    (inbox / "2026-12-03_1650.json").write_text(json.dumps({"at": "2026-12-03 16:50", "summary": "late",
                                                            "orders": [{"side": "buy", "t": "AAPL", "weight": 0.05, "p_up": 0.6, "thesis": "x"}]}))
    s = pilot.step(s, q, odds, datetime(2026, 12, 3, 17, 0, tzinfo=ET), pilot.read_inbox(inbox))
    assert "2026-12-03_1650" not in s["files_done"]
    s = pilot.step(s, q, odds, datetime(2026, 12, 3, 23, 30, tzinfo=ET), pilot.read_inbox(inbox))
    assert s["journal"][0]["results"][0]["result"].startswith("expired") and "AAPL" not in s["positions"]


def test_pilot_check_and_lessons(tmp_path):
    import json

    from stockbot import pilot

    base = tmp_path / "data"
    base.mkdir()
    (base / "watch.json").write_text(json.dumps({"items": [{"ticker": "MSFT", "close": 400.0, "as_of": "2026-12-02"}]}))
    f = tmp_path / "2026-12-03_1215.json"
    f.write_text(json.dumps({"at": "2026-12-03 12:15", "summary": "s",
                             "orders": [{"side": "buy", "t": "MSFT", "weight": 0.1, "p_up": 0.6, "thesis": "t"}],
                             "forecasts": [{"t": "MSFT", "w": 0.5, "m": 0.6}]}))
    ok, msg = pilot.check(f, base)
    assert ok and json.loads(f.read_text())["orders"][0]["seen_px"] == 400.0
    f.write_text(json.dumps({"at": "2026-12-03 12:15", "summary": "s",
                             "orders": [{"side": "buy", "t": "ZZZ", "weight": 0.5}]}))
    ok, msg = pilot.check(f, base)
    assert not ok and "not on the watchlist" in msg
    L = tmp_path / "lessons.md"
    L.write_text("# x\n\n## Rules\n- Cap 1-month calls at 65% (overconfident).\n\n## Trade reviews\n- [S-1] a\n- [S-2] b\n")
    got = pilot.read_lessons(L)
    assert got["rules"] == ["Cap 1-month calls at 65% (overconfident)."] and got["reviews"] == ["[S-2] b", "[S-1] a"]


def test_technical_ratings_follow_tradingview_rules():
    import numpy as np
    import pandas as pd

    from stockbot import technicals as T

    idx = pd.bdate_range("2022-01-03", periods=400)

    def bars(c):
        c = np.asarray(c, float)
        return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=idx)

    up = T.rate(bars(100 * 1.002 ** np.arange(400)))
    down = T.rate(bars(100 * 0.998 ** np.arange(400)))
    assert len(up["ma_rows"]) == 15 and len(up["osc_rows"]) == 11
    assert up["ma"]["buy"] >= 13 and up["ma"]["word"] == "Strong buy"    # nearly every average under a rising price (the fast Hull average can lag a smooth line)
    assert down["ma"]["sell"] >= 13 and down["ma"]["word"] == "Strong sell"
    assert up["summary"]["rating"] > 0 > down["summary"]["rating"]
    assert sum(up["summary"][k] for k in ("sell", "neutral", "buy")) == 26
    assert [T.word(x) for x in (0.6, 0.3, 0.0, -0.3, -0.6)] == ["Strong buy", "Buy", "Neutral", "Sell", "Strong sell"]
    w = T.weekly(bars(100 * 1.002 ** np.arange(400)))
    assert len(w) == 80 and w.index[0].weekday() == 4


def test_broker_mirrors_claude_within_hard_limits(tmp_path):
    import json
    from datetime import datetime
    from stockbot import broker, paper

    ET = paper.ET
    now = datetime(2026, 12, 14, 10, 30, tzinfo=ET)
    claude = {"updated_at": "2026-12-14 10:25", "stats": {"equity": 100_000},
              "positions": {"MSFT": {"qty": 30, "px": 400.0},     # 12% -> $240 of a $2,000 cap
                            "NVDA": {"qty": 200, "px": 150.0},    # 30% -> capped at 15% = $300
                            "BTC-USD": {"qty": 0.1, "px": 50_000.0}}}  # crypto: never mirrored
    watch = {"VOO", "MSFT", "NVDA", "AAPL", "BTC-USD"}
    pos = [{"symbol": "AAPL", "qty": "1", "market_value": "300", "current_price": "300"},   # Claude sold it
           {"symbol": "XYZ", "qty": "5", "market_value": "50", "current_price": "10"}]       # not ours: untouched
    orders, notes = broker.plan(claude, pos, 2_000, watch, 0.0, now)
    by = {o["t"]: o for o in orders}
    assert set(by) == {"AAPL", "MSFT", "NVDA"} and orders[0]["side"] == "sell"   # sells first
    assert by["AAPL"]["qty"] == 1 and by["AAPL"]["px"] == round(300 * 0.995, 2)
    assert abs(by["MSFT"]["value"] - 240) < 0.01 and by["MSFT"]["px"] == 402.0
    assert abs(by["NVDA"]["value"] - 300) < 0.01

    # stale data, or a 3% losing day for the real account: no buys
    assert broker.plan(dict(claude, updated_at="2026-12-14 09:30"), pos, 2_000, watch, 0.0, now)[0] == []
    o2, n2 = broker.plan(claude, pos, 2_000, watch, -0.04, now)
    assert [o["side"] for o in o2] == ["sell"] and "held back" in n2[0]

    # the cap is never exceeded: $1,900 already invested leaves $100 (+ the $300 AAPL sale) for buys
    full = [{"symbol": "AAPL", "qty": "1", "market_value": "300", "current_price": "300"},
            {"symbol": "VOO", "qty": "3", "market_value": "1600", "current_price": "533.33"}]
    o3, _ = broker.plan(claude, full, 2_000, watch, 0.0, now)
    assert sum(o["value"] for o in o3 if o["side"] == "buy") <= 400 + 1e-6 + sum(o["value"] for o in o3 if o["t"] == "VOO")

    # run(): off by default; paper unless ALPACA_LIVE=1; cancels only its own open orders
    (tmp_path / "paper_claude.json").write_text(json.dumps(claude))
    (tmp_path / "watch.json").write_text(json.dumps({"items": [{"ticker": t} for t in watch]}))

    class Fake:
        def __init__(self):
            self.placed, self.cancelled = [], []
        def account(self): return {"equity": "5000", "last_equity": "5000"}
        def clock(self): return {"is_open": True}
        def positions(self): return pos
        def open_orders(self): return [{"id": "a", "client_order_id": "olympus-x"}, {"id": "b", "client_order_id": "mine"}]
        def cancel(self, oid): self.cancelled.append(oid)
        def order(self, body): self.placed.append(body)

    f = Fake()
    assert broker.run(tmp_path, now, f, {}) == 0 and not f.placed  # BROKER_ENABLED not set: nothing
    broker.run(tmp_path, now, f, {"BROKER_ENABLED": "1", "BROKER_CAP": "1000"})
    assert f.cancelled == ["a"] and {b["symbol"] for b in f.placed} == {"AAPL", "MSFT", "NVDA"}
    assert all(b["type"] == "limit" and b["time_in_force"] == "day" for b in f.placed)
    nv = next(b for b in f.placed if b["symbol"] == "NVDA")
    assert abs(float(nv["qty"]) * 150 - 150) < 1  # 15% of the lowered $1,000 cap
    assert broker.Alpaca("k", "s", live=False).base == broker.PAPER_URL
    assert broker.Alpaca("k", "s", live=True).base == broker.LIVE_URL


def test_fetch_many_runs_in_parallel_keeps_order_and_skips_failures():
    import threading
    import time

    from stockbot import data

    active, peak, lock = [0], [0], threading.Lock()

    def fake(t):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        if t == "BAD":
            raise data.DataError("no data")
        return t.lower()

    start = time.time()
    out = data.fetch_many(fake, ["VOO", "BAD", "NVDA", "VOO", "AAPL", "MSFT", "QQQ", "AMD"], workers=6)
    assert list(out) == ["VOO", "NVDA", "AAPL", "MSFT", "QQQ", "AMD"]  # order kept, duplicate and failure dropped
    assert out["NVDA"] == "nvda"
    assert peak[0] > 1 and time.time() - start < 0.3  # really ran at the same time


def test_fetch_many_lets_unexpected_errors_through():
    import pytest

    from stockbot import data

    def boom(t):
        raise ValueError("bug")

    with pytest.raises(ValueError):
        data.fetch_many(boom, ["VOO"])
