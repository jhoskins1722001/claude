# stockbot

A command-line bot that:

1. **Predicts the trend of VOO** (or any ticker) using technical indicators plus a small machine-learning model, and checks honestly whether the model beats a naive baseline.
2. **Tracks your NVDA buy and sell positions**: FIFO cost basis, open lots, realized and unrealized P&L.

Prices come from Yahoo Finance via `yfinance`. Your trades are stored locally in `data/trades.csv`, which is git-ignored.

> Not financial advice. Short-term index moves are close to random, so treat the prediction as one input, not a trading signal.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## VOO trend prediction

```bash
python -m stockbot predict                 # VOO, 20-trading-day horizon, 10y of history
python -m stockbot predict --horizon 5     # 1-week outlook
python -m stockbot predict QQQ             # any other ticker
python -m stockbot predict --csv voo.csv   # offline: CSV with Date + Close columns
```

What you get:

- **Trend** (Uptrend / Sideways / Downtrend): a score from -5 to +5 built from price vs. the 20/50/200-day SMAs, the 50/200 crossover regime, MACD vs. its signal line, and 3-month momentum. RSI flags overbought (≥70) and oversold (≤30) conditions.
- **P(up in N days)**: a logistic regression trained on 10 indicator features over the full history.
- **Signal**: BULLISH or BEARISH only when the model and the technical read agree; otherwise NEUTRAL.
- **Walk-forward backtest**: the model is retrained monthly on past data only and scored on the following month. It is compared with "always predict up", which is hard to beat for an index like VOO. If the model shows no edge, the report says so.

## NVDA position tracking

```bash
python -m stockbot buy 10 135.50                          # NVDA by default, dated today
python -m stockbot buy 5 128 --date 2026-04-02 --fees 1 --note "dip buy"
python -m stockbot sell 8 172.25 --date 2026-11-20
python -m stockbot position                               # holdings + live P&L
python -m stockbot position --price 180                   # value at a price you choose
python -m stockbot trades                                 # full history with ids
python -m stockbot delete <id>                            # remove a mistaken entry
python -m stockbot buy 3 410 --ticker MSFT                # other tickers work too
```

- Sales are matched to the oldest lots first (FIFO, the US default). Fees are added to cost basis on buys and subtracted from proceeds on sells.
- The bot refuses to sell more shares than you held on that date, including for backdated entries and deletions that would leave a sale without matching shares.
- Use `--ledger path.csv` to keep the file somewhere else.

## Daily report

```bash
python -m stockbot report        # VOO prediction + NVDA position
```

To run it every weekday after the market closes, add a cron entry:

```
30 16 * * 1-5  cd /path/to/claude && .venv/bin/python -m stockbot report >> data/report.log
```

## Phone app

`app/index.html` is a private dashboard published as a Claude artifact. Open it in the Claude app on your phone and pin it for quick access. It shows:

- VOO's signal, trend score, the checks behind it, a 1-year chart with the 50/200-day averages, and the outlook at 5, 20 and 60 days
- each viewer's own trades for any stock (private: saved on their device, or in their Claude account when signed in)
- a watchlist of 16 starter stocks that viewers can edit, plus a daily signal history

`python -m stockbot snapshot` writes `data/snapshot/latest.json`, `run.json` and `watch.json` (16 starter stocks plus any `--extra` tickers people added in the app). During market hours it skips today's unfinished session. To refresh the app, run it and republish the page with the four JSON files (`latest`, `watch`, `week`, `runs`) as the page's `data/` files. Anyone with the link sees them; no sign-in or connector needed.

The page needs no phone permissions, loads no outside code, has no brokerage connection, and only its owner can change its data.

## Public website (no sign-in)

`site/` is a standalone copy of the app that anyone can open without a Claude account. Text-message previews show the Olympus Acquisitions logo card.

- Build it: `python scripts/build_site.py`, or `SITE_URL=https://jhoskins1722001.github.io/claude python scripts/build_site.py`. iMessage needs the full address for the preview image.
- Live at https://jhoskins1722001.github.io/claude/ (GitHub Pages, published by the refresh workflow). `netlify.toml` and `vercel.json` remain for other hosts.
- Automatic refresh: `.github/workflows/refresh.yml` runs the bot every 15 minutes on weekdays from 9:30 AM to 4:30 PM Eastern, rebuilds `site/`, publishes it on GitHub Pages, and pushes it. Outside those hours it refreshes Bitcoin only, hourly. GitHub only runs scheduled workflows from the repository's default branch, so this file also has to be on `main`.
- Manual refresh: run `python -m stockbot snapshot`, rebuild the site, then commit and push `site/`.

## Tests

```bash
pip install pytest && python -m pytest -q
```

## Claude's paper portfolio (`pilot/`)

A third simulated $100,000 account that scheduled Claude sessions run. Each session reads
`python -m stockbot pilot brief`, reviews its closed trades and graded forecasts into `pilot/lessons.md`,
and writes one decision file to `pilot/inbox/` (orders with a probability and a thesis, plus 1-week and
1-month probability forecasts). Every bot run fills those orders under hard limits (`stockbot/pilot.py`),
enforces stop-losses, and grades the forecasts against the model's. Instructions for the sessions are in
`pilot/PILOT.md`. Nothing touches a brokerage.
