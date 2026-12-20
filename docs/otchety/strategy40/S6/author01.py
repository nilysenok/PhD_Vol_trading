"""S6-01 author implementation for in-memory synthetic data."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from fractions import Fraction
from math import fsum, isfinite, log1p
from statistics import median

FIRST, REF_TIME, DECISION, LIMIT = 600, 1070, 1100, 1140
PREFIX = (1070, 1080, 1090)
ARMS = ("N", "RA", "A", "UB", "B", "HC", "C")
FEE = .0005
ZERO = Fraction(0)

@dataclass(frozen=True)
class Bar:
    minute: int
    opening: float
    low: float
    high: float
    close: float
    volume: float
    dps: float = 0
    div_block: bool = False

    def validate(self):
        if (not all(isfinite(x) for x in (self.opening, self.low, self.high,
                                         self.close, self.volume, self.dps))
                or self.low <= 0 or self.volume < 0
                or not self.low <= self.opening <= self.high
                or not self.low <= self.close <= self.high):
            raise ValueError("invalid closed bar")

    def normalize(self, volume_factor):
        if not isfinite(volume_factor) or volume_factor <= 0:
            raise ValueError("invalid normalization")
        return replace(self, volume=self.volume * volume_factor, opening=self.opening / volume_factor,
                       low=self.low / volume_factor, high=self.high / volume_factor,
                       close=self.close / volume_factor, dps=self.dps / volume_factor)

@dataclass(frozen=True)
class Prefix:
    state: str
    permits: frozenset[str] = frozenset()

    def mask(self):
        return sum(1 << i for i, arm in enumerate(ARMS) if arm in self.permits)


def filters(bars, anchor, d, previous_close):
    if (anchor is None or d is None or not isfinite(d) or d <= 0
            or not isfinite(anchor) or previous_close is None
            or not isfinite(previous_close) or previous_close <= anchor):
        return Prefix("OUTSIDE_ANCHOR")
    # Each decimal coefficient is exact. Prices and volumes retain their binary64 values.
    observed = {}
    try:
        for bar in bars:
            if bar.minute in observed:
                raise ValueError("duplicate prefix key")
            bar.validate()
            observed[bar.minute] = bar
    except ValueError:
        return Prefix("ERROR")
    if set(observed) != set(PREFIX) or any(row.volume == 0 for row in observed.values()):
        return Prefix("NOT_READY")
    x, y, z = (observed[m] for m in PREFIX)
    l1, l2, l3 = (Fraction(row.low) for row in (x, y, z))
    h1, h2, h3 = (Fraction(row.high) for row in (x, y, z))
    c1, c2, c3 = (Fraction(row.close) for row in (x, y, z))
    l, d = Fraction(anchor), Fraction(d)
    if not ZERO < c3 - l <= d / 2:
        return Prefix("DISTANCE")
    ra = c1 > l >= c2 and c3 > l
    ub = (c1 - l) + (c2 - l) + (c3 - l) > 0
    weighted = sum(Fraction(row.volume) * (c - l) for row, c in zip((x, y, z), (c1, c2, c3)))
    hc = min(l1, l2, l3) > l
    width = h1 - l1
    middle, upper = l1 + width / 2, h1 - width / 4
    compact = (hc and ZERO < width <= d / 4 and min(l2, l3) >= l1 and max(h2, h3) <= h1
               and l2 <= l1 + width / 4 and c2 >= middle and h3 >= upper and middle <= c3 <= upper)
    flags = (True, ra, ra and l2 >= l - d / 10, ub, weighted > 0, hc, compact)
    return Prefix("READY", frozenset(arm for arm, flag in zip(ARMS, flags) if flag))

@dataclass(frozen=True)
class Point:
    minute: int
    side: int
    volume: float
    level: float

@dataclass(frozen=True)
class Ref:
    status: str
    close: float | None = None
    d: float = 0
    a20: float = 0
    vbar20: float = 0
    q0: float = 0
    points: tuple[Point, ...] = ()

    @property
    def vote(self):
        return sum((p.side * Fraction(p.volume) for p in self.points), ZERO)

    @property
    def anchor(self):
        return next((p.level for p in reversed(self.points) if p.side == 1), None)


def standard(bars):
    observed = [b for b in bars if FIRST <= b.minute < LIMIT]
    last = FIRST - 10
    for bar in observed:
        if bar.minute < last + 10:
            raise ValueError("unordered, overlapping or duplicate bars")
        bar.validate()
        last = bar.minute
    return observed


def true_range(bars, previous):
    high, low = max(b.high for b in bars), min(b.low for b in bars)
    if previous is None:
        return None
    return max(high - low, abs(high - previous), abs(low - previous))


def crossings(bars, d, vbar, zones):
    cum_volume = cum_value = 0.0
    points = []
    for bar in bars:
        cum_volume += bar.volume
        cum_value += bar.volume * ((bar.high + bar.low + bar.close) / 3)
        if not cum_volume or d <= 0:
            zones = False, False
            continue
        w = cum_value / cum_volume
        top, bottom = w + .6 * d, w - .6 * d
        next_zones = bar.close >= top, bar.close <= bottom
        if 660 <= bar.minute < 1020 and bar.minute % 10 == 0 and bar.volume >= 3 * vbar > 0:
            for i, side, level in ((0, 1, top), (1, -1, bottom)):
                if next_zones[i] and not zones[i]:
                    points.append(Point(bar.minute, side, bar.volume, level))
        zones = next_zones
    return tuple(points), zones


def reference(previous_days, current):
    """Calculate REF only from prior STANDARD days and the current 17:50 prefix."""
    try:
        history = [standard(day) for day in previous_days]
        today = standard(b for b in current if b.minute < REF_TIME)
    except ValueError:
        return Ref("error")
    history = [day for day in history if day]
    tr, volumes, sizes = [], [], []
    previous = None
    zones = False, False
    for day in history:
        d0 = fsum(tr[-14:]) / 14 if len(tr) >= 14 else 0
        _, zones = crossings(day, d0, 0, zones)
        value = true_range(day, previous)
        if value is not None:
            tr.append(value)
        volumes.append(fsum(b.volume for b in day))
        sizes.append(len(day))
        previous = day[-1].close
    terminal = next((b for b in today if b.minute == REF_TIME - 10), None)
    if terminal is None:
        return Ref("missing")
    if not terminal.volume:
        return Ref("zero")
    if len(tr) < 20:
        return Ref("not_ready")
    d, a20 = fsum(tr[-14:]) / 14, fsum(tr[-20:]) / 20
    vbar, q0 = fsum(volumes[-20:]) / sum(sizes[-20:]), median(volumes[-20:])
    if min(d, a20, vbar, q0) <= 0:
        return Ref("not_ready", terminal.close, d, a20, vbar, q0)
    points, _ = crossings(today, d, vbar, zones)
    result = Ref("event", terminal.close, d, a20, vbar, q0, points)
    return result if result.vote > 0 else replace(result, status="rejected")


def decision(ref, day_bars, arm):
    """Return evaluation time and predicate state, independent of book occupancy."""
    if arm not in (*ARMS, "REF"):
        raise ValueError("unknown arm")
    if ref.status != "event":
        return REF_TIME, Prefix("NO_REF")
    if arm == "REF":
        return REF_TIME, Prefix("REF", frozenset({"REF"}))
    prefix = filters((b for b in day_bars if REF_TIME <= b.minute < DECISION),
                     ref.anchor, ref.d, ref.close)
    if prefix.state == "OUTSIDE_ANCHOR":
        return REF_TIME, replace(prefix, permits=frozenset(ARMS))
    return DECISION, prefix

@dataclass(frozen=True)
class Open:
    day: date
    minute: int
    price: float
    div_block: bool = False


def terminal(candidates, day, edge):
    """Earliest eligible own opening, with observed continuation separate."""
    eligible = sorted((x for x in candidates if x.day == day and DECISION <= x.minute < LIMIT),
                      key=lambda x: x.minute)
    if eligible:
        first = eligible[0]
        if first.div_block:
            return "DIV", first
        if not isfinite(first.price) or first.price <= 0:
            return "ERROR", first
        return "BOUGHT", first
    continuation = max([edge, *((x.day, x.minute) for x in candidates)])
    return ("EXPIRED" if continuation >= (day, LIMIT) else "PENDING"), None


def next_weekday(day):
    tomorrow = day + timedelta(days=1)
    while tomorrow.weekday() > 4:
        tomorrow += timedelta(days=1)
    return tomorrow

@dataclass(frozen=True)
class Campaign:
    ticker: str
    start: tuple[date, int]
    end: tuple[date, int] | None
    net: float

@dataclass
class Book:
    states: dict = field(default_factory=dict)
    buys: list[Open] = field(default_factory=list)
    sales: list[Open] = field(default_factory=list)
    campaigns: list[Campaign] = field(default_factory=list)
    daily: dict[date, float] = field(default_factory=dict)
    fees: float = 0
    gross: float = 0
    dividends: float = 0
    exposure: dict[date, float] = field(default_factory=dict)
    active: bool = False
    error: tuple[date, int] | None = None


def allowed(active=False, held=False, sold=False):
    return not (active or held or sold)

def book(ticker, days, arm, *, start, edge, held=None, active=False, evaluations=None):
    """One paper, one arm. Close processing precedes book snapshot and then opens."""
    ledger = Book(active=active)
    price = held.price if held else None
    campaign_net = 0.0
    history = []
    for day, bars in sorted(days.items()):
        if day > edge[0]:
            break
        if evaluations is not None and day in evaluations:
            when, prefix = evaluations[day]
        else:
            when, prefix = decision(reference(history, bars), bars, arm)
        history.append(bars)
        if day < start:
            continue
        ledger.daily[day] = 0
        inherited, closed, held_closes = held is not None, 0, 0
        sold = False
        order = False
        openings, closings = {}, {}
        duplicates = set()
        for bar in bars:
            if openings and bar.minute < (previous_minute := next(reversed(openings))) + 10:
                duplicates.add(max(bar.minute, previous_minute))
            openings[bar.minute] = bar
            closings[bar.minute + 10] = bar
        ticks = sorted({when, LIMIT, *openings, *closings})
        for minute in ticks:
            if (day, minute) > edge:
                break
            if (bar := closings.get(minute)) is not None:
                try:
                    if bar.minute in duplicates:
                        raise ValueError("duplicate bar")
                    bar.validate()
                except ValueError:
                    ledger.error = day, minute
                    break
                closed += 1
                if held is not None:
                    held_closes += 1
                    move = log1p((bar.close - price) / price)
                    ledger.daily[day] += move
                    ledger.gross += move
                    campaign_net += move
                    price = bar.close
            if minute == when:
                if prefix.state == "ERROR":
                    ledger.error = day, minute
                    break
                if arm in prefix.permits:
                    order = allowed(ledger.active, held is not None, sold)
                    ledger.states[day] = "SUBMITTED" if order else "BLOCKED"
                else:
                    ledger.states[day] = prefix.state
            if minute == LIMIT and order:
                ledger.states[day] = "EXPIRED"
                order = False
            if (bar := openings.get(minute)) is None:
                continue
            if minute in duplicates or not isfinite(bar.opening) or bar.opening <= 0:
                ledger.error = day, minute
                break
            current = Open(day, minute, bar.opening, bar.div_block)
            if held is not None:
                move = log1p((current.price - price) / price)
                distribution = .87 * bar.dps / price
                net = move + distribution
                ledger.daily[day] += net
                ledger.gross += move
                ledger.dividends += distribution
                campaign_net += net
                price = current.price
                if (day, minute) >= (next_weekday(held.day), 610):
                    ledger.sales.append(current)
                    ledger.fees += FEE
                    ledger.daily[day] -= FEE
                    ledger.campaigns.append(Campaign(ticker, (held.day, held.minute),
                                                       (day, minute), campaign_net - FEE))
                    held, sold = None, True
            if order and DECISION <= minute < LIMIT:
                status, _ = terminal([current], day, edge)
                ledger.states[day] = status
                order = False
                if status == "BOUGHT":
                    held, price = current, current.price
                    campaign_net = -FEE
                    ledger.buys.append(current)
                    ledger.fees += FEE
                    ledger.daily[day] -= FEE
        if closed:
            ledger.exposure[day] = max(float(inherited), held_closes / closed)
        if ledger.error:
            break
        if order:
            ledger.states[day] = "EXPIRED" if edge >= (day, LIMIT) else "PENDING"
    if held:
        ledger.campaigns.append(Campaign(ticker, (held.day, held.minute), None, campaign_net))
    return ledger


def rank(campaigns, first, last):
    eligible = [c for c in campaigns if first <= c.start[0] <= last]
    if any(c.end is not None and c.end[0] > last for c in eligible):
        raise ValueError("provide the right-edge valuation for the part")
    ordered = sorted(eligible, key=lambda x: (-x.net, x.start, x.ticker))
    count = min(len(ordered), max(1, round(.05 * len(ordered))))
    deductions = {}
    for c in ordered[:count]:
        day = c.end[0] if c.end is not None else last
        deductions[day] = deductions.get(day, 0) + c.net
    return ordered[:count], deductions


def reduce_money(daily, campaigns, first, last, exposure=None, rate=None):
    total = fsum(value for day, value in daily.items() if first <= day <= last)
    exposure, rate = exposure or {}, rate or {}
    funding = fsum(value * rate.get(day, 0) for day, value in exposure.items() if first <= day <= last)
    removed, deductions = rank(campaigns, first, last)
    return total, total - fsum(deductions.values()), total - funding, removed, deductions


def make_bars(rows, minutes=PREFIX):
    return [Bar(m, c, lo, hi, c, v) for m, (lo, hi, c, v) in zip(minutes, rows)]


def oracle_results():
    """Calculate the hand-specified ORACLE01 cases as scalar results."""
    out = {}
    t = make_bars([(100.5, 102, 101, 1), (99.5, 101, 99.5, 1), (100, 102, 101, 1)])
    z = make_bars([(100.5, 102.5, 101.5, 1), (100.75, 102, 101.75, 1), (101, 102.25, 101.75, 1)])

    def changed(seq, index, **fields):
        return [replace(bar, **fields) if i == index else bar for i, bar in enumerate(seq)]

    def flat(prices, volumes):
        return make_bars([(c, c, c, v) for c, v in zip(prices, volumes)])

    wide = changed(changed(z, 0, high=103), 2, high=102.375)
    for name, rows in {
        "t": t, "t_low_equal": changed(t, 1, low=99), "t_low_below": changed(t, 1, low=98.99),
        "t_close_equal": changed(t, 1, close=100, opening=100), "z": z, "z_escape": changed(z, 2, high=102.6),
        "z_width_equal": wide, "z_width_above": changed(wide, 0, high=103.01),
        "z_quarters_equal": changed(changed(z, 1, low=101), 2, high=102),
        "z_lower_miss": changed(z, 1, low=101.01), "z_upper_miss": changed(z, 2, high=101.99),
        "z_close_equal": changed(changed(z, 1, close=101.5, opening=101.5), 2, close=102, opening=102),
        "weighted_only": flat((99, 99, 102), (1, 1, 4)), "unweighted_only": flat((99, 102, 102), (9, 1, 1)),
        "both_equal": flat((99, 99, 102), (1, 1, 1)), "weighted_equal": flat((99, 100, 102), (2, 1, 1)),
        "flat": flat((101,) * 3, (1, 2, 4)), "flat_reverse": flat((101,) * 3, (4, 2, 1)),
        "distance_equal": changed(t, 2, close=105, high=105),
        "distance_above": changed(t, 2, close=105.01, high=105.01), "distance_zero": changed(t, 2, close=100),
    }.items():
        out["prefix." + name] = filters(rows, 100, 10, 101).mask()
    for name, rows, anchor, close, status in (
        ("anchor_equal", t, 100, 100, "OUTSIDE_ANCHOR"), ("anchor_missing", t, None, 101, "OUTSIDE_ANCHOR"),
        ("missing", [t[0], t[2]], 100, 101, "NOT_READY"), ("shifted", changed(t, 1, minute=1081), 100, 101, "NOT_READY"),
        ("zero", changed(t, 1, volume=0), 100, 101, "NOT_READY"), ("all_zero", flat((101,)*3, (0,)*3), 100, 101, "NOT_READY"),
        ("negative", changed(t, 1, volume=-1), 100, 101, "ERROR"), ("duplicate", t + [t[1]], 100, 101, "ERROR"),
        ("invalid_ohlc", changed(t, 1, low=100), 100, 101, "ERROR"),
    ):
        out["prefix." + name] = filters(rows, anchor, 10, close).state == status

    friday, monday, tuesday = date(2018, 2, 16), date(2018, 2, 19), date(2018, 2, 20)
    prior = [friday - timedelta(days=i) for i in range(1, 45) if (friday - timedelta(days=i)).weekday() < 5][:26]
    warm = [Bar(m, 100, 95 if m == 600 else 100, 105 if m == 600 else 100, 100, 1) for m in range(600, 1140, 10)]
    base = [Bar(m, p, p, p, p, 3 if m == 660 else 1)
            for m in range(600, REF_TIME, 10) for p in (100 if m < 660 else 110 if m == 660 else 110.5,)]
    base += make_bars([(110, 112, 111, 1), (110.25, 111.5, 111.25, 1), (110.5, 111.75, 111.25, 1)])
    base += make_bars([(100, 100, 100, 1)]*4, range(1100, 1140, 10))
    after = make_bars([(102, 102, 102, 1)]*3, (600, 610, 620))

    def trade(friday_bars=base, tail=None, arm="N", edge=(monday, 630), **state):
        return book("AA", {**dict.fromkeys(prior, warm), friday: friday_bars,
                           **({monday: after} if tail is None else tail)}, arm, start=friday, edge=edge, **state)

    def cut(rows, minute):
        return [b for b in rows if b.minute != minute]

    ref = reference([warm]*26, base)
    path = trade(arm="REF")
    late = trade(tail={monday: [after[0], Bar(620, 101, 101, 101, 101, 1)]})
    cross = trade(tail={monday: after[:1], tuesday: [after[1]]}, edge=(tuesday, 620))
    right = trade(tail={}, edge=(friday, LIMIT))
    lost = cut(base, 1080)
    zero_vote = changed(base, 7, opening=90, low=90, high=90, close=90, volume=3)
    down = changed(changed(base, 6, opening=114, low=114, high=114, close=114, volume=6),
                   7, opening=86, low=86, high=86, close=86, volume=3)
    down_ref = reference([warm]*26, down)
    cancelled = reference([warm]*26, zero_vote)
    if cancelled.status != "rejected": raise ValueError("tie must reject")
    low_ref = reference([warm]*26, changed(base, 46, opening=109, low=109, high=109, close=109))
    out.update({"ref." + k: v for k, v in dict(
        a14=ref.d, a20=ref.a20, vbar20=ref.vbar20, q0=ref.q0, anchor=ref.anchor, vote=float(ref.vote),
        mask=decision(ref, base, "N")[1].mask(), buy_minute=path.buys[0].minute, sell_minute=path.sales[0].minute,
        fee=path.fees, gross=path.gross, net=path.campaigns[0].net, portfolio_pp=100 * path.campaigns[0].net / 17,
        missing=reference([warm]*26, cut(base, 1060)).status == "missing",
        zero=reference([warm]*26, changed(base, 46, volume=0)).status == "zero",
        cancel_vote=float(cancelled.vote),
        last_down_anchor=down_ref.anchor, last_down_legacy_level=down_ref.points[-1].level,
        last_down_vote=float(down_ref.vote), last_down_outside=decision(down_ref, down, "N")[0] == REF_TIME,
        low_close_outside=decision(low_ref, base, "N")[0] == REF_TIME,
        missing_prefix=trade(lost).states[friday] == "NOT_READY" and bool(trade(lost, arm="REF").buys),
        late_sell_minute=late.sales[0].minute, late_sell_net=late.campaigns[0].net,
        next_day_sale=cross.sales[0].day == tuesday, open_right_edge=right.campaigns[0].end is None and right.fees == FEE,
    ).items()})
    candidate = lambda m, blocked=False, day=friday: Open(day, m, 100, blocked)
    status = lambda xs, edge=(friday, LIMIT): terminal(xs, friday, edge)[0]
    evaluator = {friday: (DECISION, Prefix("READY", frozenset({"N"})))}
    seeded = candidate(DECISION, day=friday - timedelta(days=1))
    same = book("AA", {friday: [base[-4]]}, "N", start=friday, edge=(friday, LIMIT), held=seeded, evaluations=evaluator)
    earlier = book("AA", {friday: [z[1]]}, "N", start=friday, edge=(friday, LIMIT), held=seeded, evaluations=evaluator)
    bad = changed(base, 50, close=1)
    fdiv = changed(base, 50, div_block=True)
    no_open = cut(cut(cut(cut(base, 1100), 1110), 1120), 1130)
    out.update({"phase." + k: v for k, v in dict(
        open_1820=trade().buys[0].minute == 1100, open_1830=trade(cut(base, 1100)).buys[0].minute == 1110,
        div=status([candidate(1100, True), candidate(1110)]) == "DIV",
        open_1850=status([candidate(1130)]) == "BOUGHT",
        expired_next=status([candidate(1140)]) == status([candidate(600, day=monday)]) == "EXPIRED",
        pending=trade(no_open, {}, edge=(friday, 1120)).states[friday] == "PENDING",
        expired_edge=trade(no_open, {}, edge=(friday, 1140)).states[friday] == "EXPIRED",
        active=trade(active=True).states[friday] == "BLOCKED", occupied=not allowed(held=True),
        sold_today=not allowed(sold=True), same_open_sale=same.states[friday] == "BLOCKED" and bool(same.sales),
        intervening_sale=earlier.states[friday] == "BLOCKED" and earlier.sales[0].minute == 1080,
        future_prefix=decision(ref, bad, "N") == decision(ref, base, "N") and reference([warm]*26, bad) == ref,
        same_open_div=decision(ref, fdiv, "N") == decision(ref, base, "N") and trade(fdiv).states[friday] == "DIV",
        bad_close_retains_open=bool(trade(bad).buys and trade(bad).error),
    ).items()})
    days = [friday + timedelta(days=i) for i in range(21)]
    camps = [Campaign("AA", (d, 1100), (days[i+1], 610), 20-i) for i, d in enumerate(days[:-1])]
    money = {c.end[0]: c.net for c in camps}
    total, k, _, removed, deductions = reduce_money(money, camps, days[0], days[-1])
    tied = [camps[0], replace(camps[1], net=20), *camps[2:]]
    tie_total, tie_k, _, tie, _ = reduce_money(money | {days[2]: 20}, tied, days[0], days[-1])
    names, _ = rank([replace(camps[0], ticker="BB"), camps[0]], days[0], days[-1])
    old, new = replace(camps[0], net=5), Campaign("AA", (days[1], 1100), (days[1], 1130), 1)
    part_net, part_k, _, part, _ = reduce_money({days[1]: 4}, [old, new], days[1], days[1])
    _, full_k, _, full, _ = reduce_money({days[0]: 2, days[1]: 4}, [old, new], days[0], days[1])
    _, _, rf_x, _, _ = reduce_money({friday: .02 - .001}, [], friday, friday, {friday: 1}, {friday: .002})
    out.update({"ledger." + key: value for key, value in dict(
        net=total, k=k, top=removed[0].net, tie_net=tie_total, tie_k=tie_k, tie_early=tie[0] == camps[0],
        tie_ticker=names[0].ticker == "AA", deduct_on_exit=deductions == {days[1]: 20},
        carry=old.start[0] < days[1] == old.end[0], part_net=part_net, part_k=part_k, part_top=part[0].net,
        full_k=full_k, full_top=full[0].net, rf_x=rf_x,
    ).items()})
    return out
