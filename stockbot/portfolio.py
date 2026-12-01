"""Buy/sell position tracking (FIFO lots) backed by a CSV ledger."""
from __future__ import annotations

import csv
import uuid
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path

DEFAULT_LEDGER = Path("data/trades.csv")
FIELDS = ["id", "date", "ticker", "side", "shares", "price", "fees", "note"]


@dataclass
class Trade:
    id: str
    date: str
    ticker: str
    side: str      # BUY or SELL
    shares: float
    price: float
    fees: float = 0.0
    note: str = ""


@dataclass
class Lot:
    date: str
    shares: float
    cost_per_share: float  # includes buy fees


@dataclass
class ClosedSale:
    date: str
    shares: float
    proceeds: float
    cost_basis: float

    @property
    def pnl(self) -> float:
        return self.proceeds - self.cost_basis


@dataclass
class Position:
    ticker: str
    lots: list[Lot]
    sales: list[ClosedSale]

    @property
    def shares(self) -> float:
        return sum(l.shares for l in self.lots)

    @property
    def cost_basis(self) -> float:
        return sum(l.shares * l.cost_per_share for l in self.lots)

    @property
    def avg_cost(self) -> float:
        return self.cost_basis / self.shares if self.shares else 0.0

    @property
    def realized_pnl(self) -> float:
        return sum(s.pnl for s in self.sales)


class Ledger:
    def __init__(self, path: str | Path = DEFAULT_LEDGER):
        self.path = Path(path)

    def trades(self, ticker: str | None = None) -> list[Trade]:
        if not self.path.exists():
            return []
        with self.path.open(newline="") as f:
            rows = [Trade(**{**r, "shares": float(r["shares"]), "price": float(r["price"]),
                             "fees": float(r["fees"] or 0)}) for r in csv.DictReader(f)]
        if ticker:
            rows = [t for t in rows if t.ticker == ticker.upper()]
        return sorted(rows, key=lambda t: t.date)  # stable: same-day trades keep entry order

    def _write(self, trades: list[Trade]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for t in trades:
                w.writerow(asdict(t))

    def record(self, side: str, ticker: str, shares: float, price: float,
               when: str | None = None, fees: float = 0.0, note: str = "") -> Trade:
        side, ticker = side.upper(), ticker.upper()
        if side not in ("BUY", "SELL"):
            raise ValueError("side must be BUY or SELL")
        if shares <= 0 or price <= 0 or fees < 0:
            raise ValueError("shares and price must be positive, fees non-negative")
        when = when or date.today().isoformat()
        date.fromisoformat(when)  # validate YYYY-MM-DD
        trade = Trade(uuid.uuid4().hex[:8], when, ticker, side, shares, price, fees, note)
        all_trades = self.trades()
        # Validate the whole history with the new trade in place (catches overselling, incl. backdated sells).
        build_position(ticker, [t for t in all_trades if t.ticker == ticker] + [trade])
        self._write(all_trades + [trade])
        return trade

    def delete(self, trade_id: str) -> Trade:
        all_trades = self.trades()
        match = [t for t in all_trades if t.id == trade_id]
        if not match:
            raise KeyError(f"no trade with id {trade_id}")
        rest = [t for t in all_trades if t.id != trade_id]
        build_position(match[0].ticker, [t for t in rest if t.ticker == match[0].ticker])
        self._write(rest)
        return match[0]

    def position(self, ticker: str) -> Position:
        return build_position(ticker.upper(), self.trades(ticker))


def build_position(ticker: str, trades: list[Trade]) -> Position:
    lots: list[Lot] = []
    sales: list[ClosedSale] = []
    for t in sorted(trades, key=lambda t: t.date):
        if t.side == "BUY":
            lots.append(Lot(t.date, t.shares, (t.shares * t.price + t.fees) / t.shares))
            continue
        held = sum(l.shares for l in lots)
        if t.shares > held + 1e-9:
            raise ValueError(f"{t.date}: cannot sell {t.shares:g} {ticker}, only {held:g} held at that date")
        remaining, cost = t.shares, 0.0
        while remaining > 1e-9:
            lot = lots[0]
            take = min(lot.shares, remaining)
            cost += take * lot.cost_per_share
            lot.shares -= take
            remaining -= take
            if lot.shares <= 1e-9:
                lots.pop(0)
        sales.append(ClosedSale(t.date, t.shares, t.shares * t.price - t.fees, cost))
    return Position(ticker, lots, sales)


def format_position(pos: Position, price: float | None = None) -> str:
    lines = [f"=== {pos.ticker} position ==="]
    if not pos.lots and not pos.sales:
        return lines[0] + "\nNo trades recorded yet."
    lines.append(f"Shares held:       {pos.shares:,.4g}")
    if pos.shares:
        lines.append(f"Average cost:      ${pos.avg_cost:,.2f}")
        lines.append(f"Cost basis:        ${pos.cost_basis:,.2f}")
    if price is not None and pos.shares:
        value = pos.shares * price
        unreal = value - pos.cost_basis
        lines += [
            f"Current price:     ${price:,.2f}",
            f"Market value:      ${value:,.2f}",
            f"Unrealized P&L:    ${unreal:+,.2f} ({unreal / pos.cost_basis:+.2%})",
        ]
    lines.append(f"Realized P&L:      ${pos.realized_pnl:+,.2f}")
    if price is not None and pos.shares:
        lines.append(f"Total P&L:         ${pos.realized_pnl + pos.shares * price - pos.cost_basis:+,.2f}")
    if pos.lots:
        lines += ["", "Open lots (FIFO order):"]
        for l in pos.lots:
            extra = f"   {(price / l.cost_per_share - 1):+.1%}" if price else ""
            lines.append(f"  {l.date}  {l.shares:>10,.4g} sh @ ${l.cost_per_share:,.2f}{extra}")
    if pos.sales:
        lines += ["", "Closed sales:"]
        for s in pos.sales:
            lines.append(f"  {s.date}  {s.shares:>10,.4g} sh  proceeds ${s.proceeds:,.2f}  P&L ${s.pnl:+,.2f}")
    return "\n".join(lines)


def format_trades(trades: list[Trade]) -> str:
    if not trades:
        return "No trades recorded."
    lines = [f"{'ID':<9}{'Date':<12}{'Ticker':<7}{'Side':<6}{'Shares':>10}{'Price':>12}{'Fees':>8}  Note"]
    for t in trades:
        lines.append(f"{t.id:<9}{t.date:<12}{t.ticker:<7}{t.side:<6}{t.shares:>10,.4g}"
                     f"{t.price:>12,.2f}{t.fees:>8,.2f}  {t.note}")
    return "\n".join(lines)
