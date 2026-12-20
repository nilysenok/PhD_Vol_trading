"""Round 58 execution on caller-supplied synthetic sessions only."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, floor, isfinite, log
from statistics import median

ARMS = ("A", "Aкасание", "B", "Bзадержка", "C")
T0, T1, T2, T3, DEADLINE = 600, 610, 620, 630, 870
STEP = 10
FEE = 0.0005


def positive(value):
    return value is not None and isfinite(value) and value > 0


@dataclass(frozen=True)
class Bar:
    open: float | None = None
    close: float | None = None
    high: float | None = None
    low: float | None = None
    turnover: float | None = None
    full: bool = True
    open_available: bool = True
    close_available: bool = True
    turnover_verified: bool = False

    def opening(self):
        return self.open if self.open_available and positive(self.open) else None

    def closing(self):
        return self.close if self.full and self.close_available and positive(self.close) else None


@dataclass(frozen=True)
class Session:
    """Ordinal common trading date, and minutes in the paper's main session.

    Include explicit nontrading rows. A missing ordinal implies unknown coverage.
    Slots and the terminal slot are the established calendar, independent of bars.
    Lot and corporate_safe must already be known by the planned decision.
    """
    day: int
    ticker: str
    slots: tuple[int, ...]
    last_slot: int | None
    bars: dict[int, Bar]
    corporate_safe: bool | None = None
    units_verified: bool = False
    lot: int | None = None
    trading: bool = True
    source_available: bool = False
    corporate_source: str | None = None

    def bar(self, slot):
        if self.trading and slot in self.slots and slot >= T0:
            return self.bars.get(slot, Bar(full=False))
        return Bar(full=False)


@dataclass(frozen=True)
class Settings:
    capital: float = 10_000_000
    participation: float = 0.10
    adverse_bp: float = 2
    delay: bool = False
    fill: float = 1
    trade_from: int | None = None

    def __post_init__(self):
        if (not positive(self.capital) or not 0 < self.participation <= 1
                or not isfinite(self.adverse_bp) or not 0 <= self.adverse_bp < 10000
                or not 0 <= self.fill <= 1):
            raise ValueError("invalid execution settings")


@dataclass(frozen=True)
class Order:
    ticker: str
    day: int
    decision: int
    expected_open: int
    limit: float
    reference: float
    residual: float
    signal_close: float
    sigma: float
    target: float
    corporate_source: str | None


@dataclass(frozen=True)
class Fill:
    ticker: str
    day: int
    slot: int
    side: str
    quantity: float
    price: float
    commission: float
    reason: str

    @property
    def nominal(self):
        return self.quantity * self.price


@dataclass
class Result:
    diagnostic: bool
    orders: list[Order] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    reasons: dict[tuple[int, str], str] = field(default_factory=dict)
    daily: dict[int, float] = field(default_factory=dict)
    violations: set[tuple[int, str]] = field(default_factory=set)
    crossed_before_entry: set[tuple[int, str]] = field(default_factory=set)
    remaining: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def intraday(self):
        return not self.violations and not self.remaining


@dataclass
class Position:
    order: Order
    quantity: float
    mark: float
    pending: tuple[int, str] | None = None
    pressure_count: int = 0
    pressure_slot: int | None = None


def residual(session, previous, diagnostic):
    if not session.trading:
        return None, "not_trading"
    if not session.source_available:
        return None, "source_unavailable"
    if not session.units_verified or previous is not None and not previous.units_verified:
        return None, "price_units"
    if not diagnostic and session.corporate_safe is not True:
        return None, "corporate_calendar"
    if previous is None or not previous.source_available:
        return None, "reference_unavailable"
    reference = previous.bar(previous.last_slot).closing() if previous.last_slot is not None else None
    if reference is None:
        return None, "reference_unavailable"
    close = session.bar(T0).closing()
    if close is None:
        return None, "t0_unavailable"
    value = log(close) - log(reference) if not positive(close / reference) else log(close / reference)
    return (reference, close, value), ""


def turnover_cap(history, day, slot):
    usable = []
    for past in reversed(history):
        if past.day < day - 40:
            break
        bar = past.bar(slot)
        if (past.source_available and past.units_verified and past.last_slot is not None
                and past.bar(past.last_slot).closing() is not None and bar.full
                and bar.turnover_verified and bar.turnover is not None
                and isfinite(bar.turnover) and bar.turnover >= 0):
            usable.append(bar.turnover)
            if len(usable) == 20:
                return median(usable)
    return None


def make_order(session, signal, samples, history, arm, cfg, diagnostic, cash):
    current = session.day
    if DEADLINE not in session.slots:
        return None, "deadline_not_scheduled"
    recent = [value for day, value in samples if current - 120 <= day < current][-60:]
    if len(recent) != 60:
        return None, "mad_history"
    middle = median(recent)
    sigma = 1.4826 * median(abs(value - middle) for value in recent)
    if not positive(sigma):
        return None, "mad_zero"
    reference, close, r = signal
    if r >= -2 * sigma:
        return None, "nonnegative_gap" if r >= 0 else "signal_threshold"
    target = reference * exp(r / 2)
    delayed_arm = arm in ("B", "Bзадержка")
    decision = T2 if delayed_arm else T1
    if delayed_arm:
        confirm = session.bar(T1).closing()
        if confirm is None:
            return None, "t1_unavailable"
        if confirm >= target or (arm == "B" and confirm <= close):
            return None, "b_confirmation"
    expected = decision + STEP * cfg.delay
    if diagnostic:
        limit = cfg.capital / 17
    else:
        if type(session.lot) is not int or session.lot <= 0:
            return None, "lot_unavailable"
        turnover = turnover_cap(history, current, expected)
        if turnover is None:
            return None, "turnover_history"
        limit = min(cfg.participation * turnover, cash / (1 + FEE))
        if not positive(limit):
            return None, "no_reserve"
    return Order(session.ticker, current, decision, expected, limit, reference,
                 r, close, sigma, target, session.corporate_source), ""


def fill_price(raw, cfg, side):
    return raw * (1 + side * cfg.adverse_bp / 10000)


def sell(session, slot, raw, position, cfg, reason, result):
    price = fill_price(raw, cfg, -1)
    gross = position.quantity * price
    fee = gross * FEE
    result.fills.append(Fill(session.ticker, session.day, slot, "sell", position.quantity,
                             price, fee, reason))
    return gross - fee


def advance(session, signal, reason, samples, history, position, cash, arm, cfg, diagnostic, result):
    key = session.day, session.ticker
    decision = T2 if arm in ("B", "Bзадержка") else T1
    order = None
    # The deadline is a calendar event even when the expected bar is absent.
    slots = set(slot for slot in session.slots if slot >= T0) if session.trading else set()
    if signal is not None:
        slots.update((decision, decision + STEP * cfg.delay))
    else:
        result.reasons[key] = reason
    for slot in sorted(slots):
        bar = session.bar(slot)
        opening = bar.opening() if session.source_available and session.units_verified else None
        closing = bar.closing() if session.source_available and session.units_verified else None
        if position is not None:
            overdue = session.day != position.order.day or slot >= DEADLINE
            pending = position.pending
            if overdue or (pending is not None and slot >= pending[0]):
                if overdue and (opening is None or slot != DEADLINE or session.day != position.order.day):
                    result.violations.add((position.order.day, session.ticker))
                if opening is not None:
                    reason = "deadline" if overdue else pending[1]
                    cash += sell(session, slot, opening, position, cfg, reason, result)
                    position = None
        if slot == decision and signal is not None:
            order, reason = make_order(session, signal, samples, history, arm, cfg,
                                       diagnostic, cash)
            if position is not None:
                if order is not None or reason == "no_reserve":
                    reason = "carry_blocks_entry"
                order = None
            if order is None:
                result.reasons[key] = reason
            else:
                result.orders.append(order)
        if order and slot == order.expected_open:
            if opening is None:
                result.reasons[key] = "entry_open_unavailable"
            else:
                price = fill_price(opening, cfg, 1)
                quantity = order.limit * cfg.fill / price
                if not diagnostic:
                    quantity = floor(quantity / session.lot) * session.lot
                if quantity <= 0:
                    result.reasons[key] = "zero_quantity"
                else:
                    nominal = quantity * price
                    fee = nominal * FEE
                    cash -= nominal + fee
                    result.fills.append(Fill(session.ticker, session.day, slot, "buy", quantity,
                                             price, fee, "modeled_open"))
                    result.reasons[key] = "filled"
                    position = Position(order, quantity, price)
                    if opening >= order.target:
                        result.crossed_before_entry.add(key)
                    if (arm == "Aкасание" and bar.full and positive(bar.high)
                            and opening < order.target <= bar.high):
                        cash += sell(session, slot, order.target, position, cfg, "touch", result)
                        position = None
        if position is None:
            continue
        if closing is not None:
            position.mark = closing
        if position.order.day != session.day or slot <= position.order.expected_open or slot >= DEADLINE:
            continue
        if position.pending is not None:
            continue
        order_target = position.order.target
        expected_exit = slot + STEP * (1 + cfg.delay)
        if closing is not None and closing >= order_target:
            position.pending = expected_exit, "target"
        elif arm == "C":
            if closing is None or closing > position.order.signal_close:
                position.pressure_count = 0
                position.pressure_slot = None
            else:
                adjacent = position.pressure_slot == slot - STEP
                position.pressure_count = position.pressure_count + 1 if adjacent else 1
                position.pressure_slot = slot
                if position.pressure_count == 2:
                    position.pending = expected_exit, "pressure"
    if position is not None:
        result.violations.add((position.order.day, session.ticker))
    return position, cash


def simulate_arm(sessions, arm, cfg, diagnostic):
    result = Result(diagnostic)
    by_ticker = {}
    for session in sorted(sessions, key=lambda s: (s.ticker, s.day)):
        by_ticker.setdefault(session.ticker, []).append(session)
    if len(by_ticker) > 17:
        raise ValueError("at most 17 independent reserves")
    for ticker, series in by_ticker.items():
        history, samples = [], []
        previous, position = None, None
        prior_day = None
        cash = last_equity = cfg.capital / 17
        for session in series:
            if prior_day is not None:
                if session.day <= prior_day:
                    raise ValueError("duplicate ticker/date")
                if session.day != prior_day + 1:
                    previous = None
            result.daily.setdefault(session.day, 0.0)
            signal, reason = residual(session, previous, diagnostic)
            warmup = cfg.trade_from is not None and session.day < cfg.trade_from
            position, cash = advance(session, None if warmup else signal,
                                     "warmup" if warmup else reason, samples, history,
                                     position, cash, arm, cfg, diagnostic, result)
            if signal is not None:
                samples.append((session.day, signal[2]))
            equity = cash + (position.quantity * position.mark if position else 0)
            result.daily[session.day] += equity - last_equity
            last_equity = equity
            if session.trading:
                previous = session
            history.append(session)
            prior_day = session.day
        if position is not None:
            result.remaining[ticker] = position.quantity, position.mark
    result.orders.sort(key=lambda row: (row.day, row.decision, row.ticker))
    result.fills.sort(key=lambda row: (row.day, row.slot,
                                       0 if row.side == "sell" and row.reason != "touch"
                                       else 2 if row.reason == "touch" else 1, row.ticker))
    return result


def simulate(sessions, cfg=Settings()):
    """Return all five principal results on an explicit synthetic session panel."""
    panel = tuple(sessions)
    return {arm: simulate_arm(panel, arm, cfg, False) for arm in ARMS}


def diagnose_gaps(sessions, *, allow_fractional_unfiltered=False, cfg=Settings()):
    """Conditional 1/17 price-gap profile, without corporate mask, lots or turnover."""
    if allow_fractional_unfiltered is not True:
        raise ValueError("explicit fractional unfiltered diagnostic permission required")
    panel = tuple(sessions)
    return {arm: simulate_arm(panel, arm, cfg, True) for arm in ARMS}


def passive_diagnostic(bar, limit, *, side, fraction=1.0):
    """Strict synthetic limit eligibility and fraction, with no price improvement."""
    if side not in ("buy", "sell") or not 0 <= fraction <= 1:
        raise ValueError("invalid conditional limit")
    if not bar.full or not positive(limit) or fraction == 0:
        return None
    extreme = bar.low if side == "buy" else bar.high
    if positive(extreme) and (extreme < limit if side == "buy" else extreme > limit):
        return limit, fraction
    return None
