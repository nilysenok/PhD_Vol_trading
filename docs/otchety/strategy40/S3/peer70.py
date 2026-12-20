"""Independent, data-free implementation of the round 70 interface."""

from collections import deque
from dataclasses import dataclass
from math import isfinite, log, sqrt
from statistics import median

import numpy as np


CELLS_PER_DAY = 9
CAPACITY = 3
SIGNAL_NAMES = ("A", "B", "C", "Axd", "Bxd", "Cd", "F", "D")


@dataclass
class Accumulator:
    active: bool = False
    score: float = 0.0

    def observe(self, z, rising):
        if self.active:
            self.score = max(0.0, self.score - z - 0.25)
            crossed = self.score >= 5
        else:
            self.score = max(0.0, self.score + z - 0.25)
            crossed = self.score >= 5 and rising
        if crossed:
            self.active = not self.active
            self.score = 0.0


def _median_transition(active, closes):
    if len(closes) < 60:
        return active
    old, middle, new = (
        median(closes[start : start + 20]) for start in range(0, 60, 20)
    )
    if old == middle or middle == new or old == new:
        return active
    last = closes[-1]
    if active:
        return not (last < middle and last < new)
    return old < middle < new and last > new


def _good_bar(opening, high, low, close):
    return (
        all(isfinite(x) and x > 0 for x in (opening, high, low, close))
        and low <= min(opening, close) <= max(opening, close) <= high
    )


def signals(o, h, l, c, k, end):
    """Compute each post-close signal on its own observed price history."""
    o, h, l, c = (np.asarray(field, dtype=float) for field in (o, h, l, c))
    k, end = (np.asarray(field, dtype=bool) for field in (k, end))
    if o.ndim != 1 or any(field.shape != o.shape for field in (h, l, c, k, end)):
        raise ValueError("signals expects equally sized one-dimensional arrays")

    values = {name: np.zeros(len(o), dtype=bool) for name in SIGNAL_NAMES}
    active = dict.fromkeys(SIGNAL_NAMES, False)
    cusum = Accumulator()
    closes = deque(maxlen=60)
    returns = deque(maxlen=50)
    hours = deque(maxlen=50)
    days = deque(maxlen=20)
    session_hours = []
    session_complete = True
    session = 0
    permitted_since = None
    last_channel_break = 0

    for i, (opening, high, low, close) in enumerate(zip(o, h, l, c)):
        good = _good_bar(opening, high, low, close)
        old_a, old_b = active["A"], active["B"]
        hour_history = list(hours)
        day_history = list(days)

        # Only D values published before this H1 opened enter the F diagnostic.
        if good and len(day_history) == 20:
            if close < min(item[1] for item in day_history[-10:]):
                active["F"] = False
            elif close > max(item[0] for item in day_history):
                active["F"] = True

        session_complete = session_complete and good
        if good:
            session_hours.append((high, low))
        day_switched_off = False
        if end[i] and session_complete:
            if len(day_history) == 20:
                if close < min(item[1] for item in day_history[-10:]):
                    permitted_since = None
                    active["B"] = False
                    day_switched_off = True
                elif (
                    close > max(item[0] for item in day_history)
                    and permitted_since is None
                ):
                    permitted_since = session
            days.append(
                (
                    max(item[0] for item in session_hours),
                    min(item[1] for item in session_hours),
                )
            )
        active["D"] = permitted_since is not None

        if good:
            if closes:
                current_return = log(close / closes[-1])
                if len(returns) == 50:
                    scale = sqrt(sum(value * value for value in returns) / 50)
                    if scale > 0:
                        cusum.observe(current_return / scale, close > closes[-50])
                returns.append(current_return)
            closes.append(close)
            active["A"] = cusum.active
            close_list = list(closes)
            active["C"] = _median_transition(active["C"], close_list)

            if (
                not day_switched_off
                and permitted_since is not None
                and session > permitted_since
                and len(hour_history) >= 20
                and close > max(item[0] for item in hour_history[-20:])
            ):
                active["B"] = True

            above_channel = below_channel = False
            if len(hour_history) == 50:
                above_channel = close > max(item[0] for item in hour_history)
                below_channel = close < min(item[1] for item in hour_history)
            if above_channel:
                last_channel_break = 1
            elif below_channel:
                last_channel_break = -1
            if end[i] and not k[i] and last_channel_break == -1:
                active["Axd"] = active["Bxd"] = False
            else:
                active["Axd"] |= active["A"] and not old_a
                active["Bxd"] |= active["B"] and not old_b

            if active["Cd"]:
                active["Cd"] = _median_transition(True, close_list)
            else:
                active["Cd"] = above_channel
            hours.append((high, low))

        for name in SIGNAL_NAMES:
            values[name][i] = active[name]
        if end[i]:
            session_hours.clear()
            session_complete = True
            session += 1
    return values


class PositionQueue:
    """Track pending executable events independently of trend states."""

    def __init__(self, o, state, right, month, entry_delay, exit_delay, k0):
        self.open = o
        self.state = state
        self.right = right
        self.month = month
        self.entry_delay = entry_delay
        self.exit_delay = exit_delay
        self.k0 = k0

        self.times, self.assets = o.shape
        self.position = np.zeros(self.assets, dtype=bool)
        self.buy_at = np.full(self.assets, -1, dtype=int)
        self.sell_at = np.full(self.assets, -1, dtype=int)
        self.held = np.zeros(o.shape, dtype=np.int8)
        self.orders = np.zeros_like(self.held)
        self.fills = np.zeros_like(self.held)

    def rollover(self, time):
        previous = self.right[time - 1] if time else np.zeros(self.assets, dtype=bool)
        new_right = self.right[time]
        self.buy_at.fill(-1)
        for asset in range(self.assets):
            if self.position[asset] and not new_right[asset]:
                due = time + self.exit_delay - 1
                pending = self.sell_at[asset]
                self.sell_at[asset] = min(pending, due) if pending >= 0 else due
            elif (
                self.k0
                and time
                and new_right[asset]
                and not previous[asset]
                and not self.position[asset]
                and self.state[time - 1, asset]
            ):
                self.buy_at[asset] = time + self.entry_delay - 1

    def fill_opening(self, time):
        available = np.isfinite(self.open[time]) & (self.open[time] > 0)
        can_sell = self.position & (self.sell_at >= 0) & (self.sell_at <= time)
        sold = can_sell & available
        self.position[sold] = False
        self.sell_at[sold] = -1
        self.fills[time, sold] = -1

        due = np.flatnonzero(self.buy_at == time)
        free_places = CAPACITY - int(np.count_nonzero(self.position))
        for asset in due:
            self.buy_at[asset] = -1
            if free_places and available[asset] and self.right[time, asset]:
                self.position[asset] = True
                self.fills[time, asset] = 1
                free_places -= 1
        self.held[time] = self.position

    def observe_close(self, time, overnight):
        # The interface carries O only for the tape used by execute. A missing
        # cell has no close event. No future cell is needed to place an order.
        available = np.isfinite(self.open[time]) & (self.open[time] > 0)
        active = self.state[time]
        keep = self.right[time] & active
        self.buy_at[available & ~keep] = -1

        sell = available & ~keep & self.position & (self.sell_at < 0)
        buy = available & keep & ~self.position & (self.buy_at < 0)
        boundary = 0 if overnight else 1
        self.sell_at[sell] = time + self.exit_delay + boundary
        self.buy_at[buy] = time + self.entry_delay + boundary
        self.orders[time, sell] = -1
        self.orders[time, buy] = 1

    def run(self):
        for time in range(self.times):
            if time == 0 or self.month[time] != self.month[time - 1]:
                self.rollover(time)
            self.fill_opening(time)

            # A close inside the session is observed only after the coincident
            # opening. A session-ending close precedes the next day's opening.
            if time % CELLS_PER_DAY:
                self.observe_close(time - 1, overnight=False)
            if time % CELLS_PER_DAY == CELLS_PER_DAY - 1:
                self.observe_close(time, overnight=True)

        if self.times and self.times % CELLS_PER_DAY:
            self.observe_close(self.times - 1, overnight=False)
        return {"held": self.held, "orders": self.orders, "fills": self.fills}


def execute(o, state, right, month, entry=1, exit=1, k0=False):
    """Replay the nine-cell calendar with strict post-close execution."""
    o = np.asarray(o, dtype=float)
    state, right = (np.asarray(field, dtype=bool) for field in (state, right))
    month = np.asarray(month)
    if o.ndim != 2 or state.shape != o.shape or right.shape != o.shape:
        raise ValueError("execute expects equally sized two-dimensional matrices")
    if month.shape != (len(o),):
        raise ValueError("month must describe each time row")
    if entry not in (1, 2) or exit not in (1, 2):
        raise ValueError("entry and exit delays must be 1 or 2")
    return PositionQueue(o, state, right, month, entry, exit, k0).run()
