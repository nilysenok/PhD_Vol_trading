"""Independent signal and opening-queue implementation for S3 round 70."""

import numpy as np


SIGNALS = ("A", "B", "C", "Axd", "Bxd", "Cd", "F", "D")
DAY_BARS = 9
CAPACITY = 3


def _valid_open(price):
    return np.isfinite(price) & (price > 0)


def _valid_bars(o, h, l, c):
    return (
        _valid_open(o) & _valid_open(h) & _valid_open(l) & _valid_open(c)
        & (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h)
    )


def _accumulate(active, up, down, z, direction):
    """Update A using a normalized return from a completed bar."""
    if active:
        down = max(0.0, down - z - 0.25)
        if down >= 5:
            return False, 0.0, 0.0
    else:
        up = max(0.0, up + z - 0.25)
        if up >= 5 and direction:
            return True, 0.0, 0.0
    return active, up, down


def _robust_events(prices):
    """Return C's independent entry and exit predicates for three blocks."""
    if len(prices) < 60:
        return False, False
    old, middle, new = np.median(np.asarray(prices[-60:]).reshape(3, 20), axis=1)
    if old == middle or middle == new or old == new:
        return False, False
    latest = prices[-1]
    return bool(old < middle < new and latest > new), bool(latest < min(middle, new))


def signals(o, h, l, c, k, end):
    """Return A, B, C and the five diagnostic states after each close."""
    o, h, l, c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
    k, end = (np.asarray(x, dtype=bool) for x in (k, end))
    if o.ndim != 1 or any(x.shape != o.shape for x in (h, l, c, k, end)):
        raise ValueError("signals requires aligned one-dimensional arrays")
    valid = _valid_bars(o, h, l, c)
    result = {name: np.zeros(o.size, dtype=bool) for name in SIGNALS}

    prices, highs, lows, returns = [], [], [], []
    daily_highs, daily_lows = [], []
    active_a = active_b = active_c = False
    a_xd = b_xd = c_d = f = daily_permission = False
    up = down = 0.0
    enabled_on = -1
    last_channel_break_down = False
    day = 0
    start = 0

    for idx, last in enumerate(end):
        if valid[idx]:
            close = c[idx]
            previous_a, previous_b = active_a, active_b
            above_hourly = len(highs) >= 20 and close > max(highs[-20:])
            above_131 = len(highs) >= 50 and close > max(highs[-50:])
            below_131 = len(lows) >= 50 and close < min(lows[-50:])
            if above_131 or below_131:
                last_channel_break_down = below_131
            xd_off = last and not k[idx] and last_channel_break_down

            # F sees only the completed daily bars available at the start of H1.
            if len(daily_highs) >= 20:
                if close < min(daily_lows[-10:]):
                    f = False
                elif close > max(daily_highs[-20:]):
                    f = True

            if prices:
                change = np.log(close / prices[-1])
                if len(returns) >= 50:
                    scale = np.sqrt(np.mean(np.square(returns[-50:])))
                    if scale > 0 and np.isfinite(scale) and np.isfinite(change):
                        active_a, up, down = _accumulate(
                            active_a, up, down, change / scale, close > prices[-50]
                        )
                returns.append(change)
            prices.append(close)
            highs.append(h[idx])
            lows.append(l[idx])

            # D becomes observable only at the end of a complete session.
            daily_exit = False
            if last and valid[start:idx + 1].all():
                if len(daily_highs) >= 20:
                    daily_exit = close < min(daily_lows[-10:])
                    if daily_exit:
                        daily_permission = False
                        enabled_on = -1
                    elif not daily_permission and close > max(daily_highs[-20:]):
                        daily_permission = True
                        enabled_on = day
                daily_highs.append(max(h[start:idx + 1]))
                daily_lows.append(min(l[start:idx + 1]))

            if daily_exit:
                active_b = False
            elif daily_permission and day > enabled_on and above_hourly:
                active_b = True

            c_in, c_out = _robust_events(prices)
            active_c = (active_c and not c_out) or (not active_c and c_in)
            a_xd = not xd_off and (a_xd or (active_a and not previous_a))
            b_xd = not xd_off and (b_xd or (active_b and not previous_b))
            c_d = not c_out and (c_d or above_131)

        if last:
            start = idx + 1
            day += 1
        states = (active_a, active_b, active_c, a_xd, b_xd, c_d, f, daily_permission)
        for name, value in zip(SIGNALS, states):
            result[name][idx] = value

    return result


class _Queue:
    """One position and at most one live order per instrument."""

    def __init__(self, count):
        self.held = np.zeros(count, dtype=bool)
        self.buy_at = np.full(count, -1, dtype=int)
        self.sell_at = np.full(count, -1, dtype=int)

    def close(self, idx, valid, state, right, entry, exit_, orders):
        vested = state & right
        self.buy_at[~vested] = -1
        # A pending sell survives a signal reversal.
        sell = valid & self.held & ~vested & (self.sell_at < 0)
        buy = valid & ~self.held & vested & (self.buy_at < 0) & (self.sell_at < 0)
        offset = 1 + (idx % DAY_BARS != DAY_BARS - 1)
        self.sell_at[sell] = idx + offset + exit_ - 1
        self.buy_at[buy] = idx + offset + entry - 1
        orders[sell] = -1
        orders[buy] = 1

    def change_right(self, idx, old, new, last_state, new_month, entry, exit_, k0):
        self.buy_at[~new] = -1
        if new_month:
            self.buy_at[:] = -1
        lose = self.held & old & ~new
        when = idx + exit_ - 1
        old_sell = self.sell_at[lose]
        self.sell_at[lose] = np.where(old_sell < 0, when, np.minimum(old_sell, when))
        if k0:
            buy = ~old & new & last_state & ~self.held & (self.sell_at < 0)
            self.buy_at[buy] = idx + entry - 1

    def opening(self, idx, price, right, fills):
        valid = _valid_open(price)
        sell = valid & self.held & (self.sell_at >= 0) & (self.sell_at <= idx)
        self.held[sell] = False
        self.sell_at[sell] = -1
        fills[sell] = -1

        # Buy orders expire on the one scheduled opening, even with no price.
        due = self.buy_at == idx
        eligible = np.flatnonzero(due & valid & right & ~self.held & (self.sell_at < 0))
        slots = CAPACITY - int(self.held.sum())
        buy = eligible[:slots]
        self.held[buy] = True
        self.buy_at[due] = -1
        fills[buy] = 1


def execute(o, state, right, month, entry=1, exit=1, k0=False):
    """Execute chronologically. Month-boundary orders are absent from orders."""
    o = np.asarray(o, dtype=float)
    state, right = (np.asarray(x, dtype=bool) for x in (state, right))
    month = np.asarray(month)
    if o.ndim != 2 or state.shape != o.shape or right.shape != o.shape:
        raise ValueError("execute requires aligned opening, state and right matrices")
    hours, count = o.shape
    if month.shape != (hours,) or entry not in (1, 2) or exit not in (1, 2):
        raise ValueError("invalid month calendar or execution delay")

    held = np.zeros(o.shape, dtype=bool)
    orders = np.zeros(o.shape, dtype=np.int8)
    fills = np.zeros(o.shape, dtype=np.int8)
    queue = _Queue(count)
    # The interface represents unavailable rows by NaN in the opening matrix.
    # Completed OHLC validation for signals is done separately in signals().
    close_available = _valid_open(o)

    for idx in range(hours):
        day_start = idx % DAY_BARS == 0
        prev = idx - 1
        if day_start and idx:
            queue.close(prev, close_available[prev], state[prev], right[prev],
                        entry, exit, orders[prev])

        if idx:
            new_month = month[idx] != month[prev]
            if new_month or np.any(right[idx] != right[prev]):
                queue.change_right(idx, right[prev], right[idx], state[prev],
                                   new_month, entry, exit, k0)

        queue.opening(idx, o[idx], right[idx], fills[idx])
        held[idx] = queue.held

        # Within a day the new opening is earlier in event order than the
        # preceding close becoming observable at their common nominal time.
        if not day_start:
            queue.close(prev, close_available[prev], state[prev], right[prev],
                        entry, exit, orders[prev])

    if hours:
        idx = hours - 1
        queue.close(idx, close_available[idx], state[idx], right[idx],
                    entry, exit, orders[idx])

    return {"held": held, "orders": orders, "fills": fills}
