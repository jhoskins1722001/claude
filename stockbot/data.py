"""Price data loading: Yahoo Finance via yfinance, or a local CSV file."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


class DataError(RuntimeError):
    pass


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):  # yfinance may return (field, ticker) columns
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    if "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]
    if "Close" not in df.columns:
        raise DataError("price data has no Close column")
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_convert("America/New_York").tz_localize(None) if idx.tz is not None else idx
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["Close"])
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    for col in ("Open", "High", "Low"):  # candle data; fall back to the close when a source lacks it
        if col not in df.columns:
            df[col] = df["Close"]
        df[col] = df[col].fillna(df["Close"])
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a Date column and a Close (or Adj Close) column."""
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.strip().lower() in ("date", "datetime", "timestamp")), None)
    if date_col is None:
        raise DataError(f"{path}: needs a Date column")
    df = df.set_index(date_col)
    return _normalize(df)


def fetch_history(ticker: str, period: str = "10y") -> pd.DataFrame:
    """Download daily history for `ticker` from Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise DataError("yfinance is not installed: pip install -r requirements.txt") from exc
    try:
        df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    except Exception as exc:  # network errors, rate limits
        raise DataError(f"could not download {ticker}: {exc}") from exc
    if df is None or df.empty:
        raise DataError(f"no data returned for {ticker} (check the ticker and your internet connection)")
    return _normalize(df)


def fetch_hourly(ticker: str, days: int = 5) -> pd.DataFrame:
    """Hourly bars for the last few sessions (US Eastern wall-clock times)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise DataError("yfinance is not installed: pip install -r requirements.txt") from exc
    try:
        df = yf.download(ticker, period=f"{days}d", interval="60m", auto_adjust=True, progress=False)
    except Exception as exc:
        raise DataError(f"could not download hourly {ticker}: {exc}") from exc
    if df is None or df.empty:
        raise DataError(f"no hourly data for {ticker}")
    return _normalize(df)


def fetch_minutes(ticker: str, interval: str = "5m") -> pd.DataFrame:
    """5-minute bars for the most recent trading session (US Eastern wall-clock times)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise DataError("yfinance is not installed: pip install -r requirements.txt") from exc
    try:
        df = yf.download(ticker, period="5d", interval=interval, auto_adjust=True, progress=False)
    except Exception as exc:
        raise DataError(f"could not download minute bars for {ticker}: {exc}") from exc
    if df is None or df.empty:
        raise DataError(f"no minute data for {ticker}")
    df = _normalize(df)
    last_day = df.index[-1].date()
    return df[[d.date() == last_day for d in df.index]]


def fetch_intraday(ticker: str, period: str = "60d", interval: str = "5m") -> pd.DataFrame:
    """5-minute bars for the last ~60 days (the most Yahoo keeps), regular session only, Eastern times."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise DataError("yfinance is not installed: pip install -r requirements.txt") from exc
    try:
        df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    except Exception as exc:
        raise DataError(f"could not download intraday bars for {ticker}: {exc}") from exc
    if df is None or df.empty:
        raise DataError(f"no intraday data for {ticker}")
    df = _normalize(df)
    hm = df.index.strftime("%H:%M")
    return df[(hm >= "09:30") & (hm < "16:00")]


def fetch_many(fn, tickers, workers: int = 6) -> dict:
    """Run fn(ticker) for many tickers at once instead of one after another.

    Each download mostly waits on the network, so a few at a time cuts a refresh from minutes to
    seconds. Returns {ticker: result} in the order given; tickers whose download raised DataError
    are left out, as the one-at-a-time loops did.
    """
    from concurrent.futures import ThreadPoolExecutor

    tickers = list(dict.fromkeys(tickers))

    def one(t):
        try:
            return fn(t)
        except DataError:
            return None

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tickers) or 1))) as pool:
        results = list(pool.map(one, tickers))
    return {t: r for t, r in zip(tickers, results) if r is not None}


def completed_sessions(df: pd.DataFrame, now: "datetime | None" = None) -> pd.DataFrame:
    """Drop today's row while the US session is still running, so scans only use finished days."""
    from zoneinfo import ZoneInfo

    now = now or datetime.now(ZoneInfo("America/New_York"))
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return df.iloc[:-1]
    return df


def latest_price(ticker: str) -> float:
    df = fetch_history(ticker, period="5d")
    return float(df["Close"].iloc[-1])


def get_history(ticker: str, csv: str | None = None, period: str = "10y") -> pd.DataFrame:
    return load_csv(csv) if csv else fetch_history(ticker, period)
