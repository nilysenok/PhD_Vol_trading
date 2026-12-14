"""Event audit, admission overlaps and evening displacement using saved decisions."""
from bisect import bisect_left
from collections import Counter, defaultdict
from math import fsum, log
from statistics import median

import numpy as np
import pandas as pd

from analiz131_author_tables import H, Q, PARTS, TICKERS, equal, index, part, require


def seconds(a, b):
    return int((a - b).total_seconds()) if a is not None and b is not None else None


def flows(p, table, rows):
    """Match immutable decisions, status boundaries and actual transitions."""
    data = table["positions"]
    bars = {i: b for i, b in data.groupby("ticker", sort=False)}
    events, flags, decisions, orders, edges = (
        index(table[k], "ticker", "source_id") for k in ("events", "flags", "decisions", "orders", "edges"))
    require(events.keys() == flags.keys() == decisions.keys(), "event coverage")
    require(orders.keys() == edges.keys() == {k for k, v in decisions.items() if v.selected}, "order coverage")
    legs = index(table["ledger"], "ticker", "source_id", "reason")
    changes = set()
    sales = defaultdict(list)
    for (i, source, kind), leg in legs.items():
        require(kind in ("entry", "cap") and (i, source) in orders, "ledger reason")
        require((i, leg.bar) not in changes, "duplicate transition")
        changes.add((i, leg.bar))
        b = bars[i].iloc[leg.bar]
        expect = float(kind == "entry")
        require(leg.timestamp == b.vremya and leg.price == b.open and leg.x == expect
                and leg.old_x == 1 - expect and b.position == expect, "ledger path")
        equal(leg.fee, .0005, "ledger fee")
        if not expect:
            sales[i].append(leg.timestamp)
    for i, frame in bars.items():
        sales[i].sort()
        y = frame.position.to_numpy()
        require(np.isin(y, [0., 1.]).all() and np.array_equal(frame.bar, np.arange(len(y))), "bar positions")
        for j in np.flatnonzero(y != np.r_[0., y[:-1]]):
            require((i, j) in changes, "unpublished transition")

    for key, event in events.items():
        i, source = key
        at = event.signal_time
        if at.year < 2015:
            require(key not in orders, "warmup order")
            continue
        f, decision = flags[key], decisions[key]
        require(f.route in ("DAY", "NIGHT") and (f.route != "NIGHT" or p != "DAY")
                and (f.route != "DAY" or p != "REF118"), "route")
        require(f.free == (not (f.occupied or f.sold or f.spent or f.active)), "availability")
        require(decision.selected == (f.g and f.free) and at == decision.decision_time, "decision")
        own = legacy = end = "none"
        if key in edges:
            ed = edges[key]
            own, legacy, end = ed.own_status, ed.legacy_status, ed.exit_status
            require(own in ("pending", "expired", "div", "filled")
                    and end in ("none", "pending", "mark", "filled"), "terminal status")
            require(orders[key].status == (legacy if p == "REF118" else own), "order edge")
            require(own == legacy or (own, legacy) == ("pending", "expired"), "legacy edge")
        buy = legs.get((*key, "entry"))
        sell = legs.get((*key, "cap"))
        require((buy is not None) == (own == "filled") and (sell is not None) == (end == "filled"),
                "entry or exit edge")
        require((end == "none") == (buy is None), "orphan exit")
        entry = buy.timestamp if buy else None
        exit_at = sell.timestamp if sell else None
        cap = buy.cap if buy else None
        if sell:
            require(cap == sell.cap and exit_at >= cap and exit_at > entry, "invalid deadline")
        if buy:
            require(buy.bar == orders[key].open_bar and at.normalize() == entry.normalize(), "entry index")
        window = at if f.route == "DAY" else at.normalize() + pd.Timedelta(minutes=1100)
        gap = log(buy.price / bars[i].close.iat[event.bar]) if buy else None
        k = bisect_left(sales[i], at)
        rows.append((p, i, at, source, f.route, f.g, f.free, f.occupied, f.sold, f.spent, f.active,
                     sales[i][k - 1] if k else None, own if decision.selected else decision.reason,
                     own, legacy, entry, exit_at, cap, end, seconds(entry, at), seconds(entry, window),
                     gap, seconds(exit_at, cap), seconds(exit_at, entry)))


def hour_counts(tables, events, out):
    hours = tables["T"]["day_hours"]
    for p in (*H, "DAY"):
        require(hours.equals(tables[p]["day_hours"]), "common hours")
    counts = defaultdict(Counter)
    losses = Counter()
    seen, anchors = set(), set()
    for row in hours.itertuples(index=False):
        if row.at.year < 2015:
            continue
        key = row.ticker, row.at
        require(key not in seen and row.at.hour in range(11, 17) and 0 <= row.m_mask <= 255, "hour key")
        require(row.ready == (row.reason == "ready") and (not row.discount or row.ready)
                and row.anchor == (row.discount and row.m_mask == 255), "readiness")
        seen.add(key)
        if row.anchor:
            anchors.add(key)
        r = part(row.at)
        for mask in (-1, row.m_mask):
            v = counts[r, row.at.hour, mask]
            v["reached"] += 1
            v[row.reason] += 1
            v["discount"] += int(row.discount)
            v["anchor"] += int(row.anchor)
        if not row.anchor:
            losses[r, "not_ready" if not row.ready else "no_discount" if not row.discount else "hole"] += 1
    fields = "reached ready discount anchor missing zero cold nonpositive".split()
    for r in PARTS:
        for h in range(11, 17):
            for m in range(-1, 256):
                out["hours"].append((r, h, m, *(counts[r, h, m][k] for k in fields)))
    reasons = "filter occupied_or_closed_day spent div expired pending filled not_ready no_discount hole".split()
    for p in (*H, "DAY"):
        require(events[p].keys() == anchors, "day marker coverage")
        c = Counter((part(at), v.first) for (_, at), v in events[p].items())
        for r in PARTS:
            out["loss"].extend((p, r, k, c[r, k] + losses[r, k]) for k in reasons)


def blocked(flow, day, previous):
    if day is not None:
        if day.own == "filled":
            return "day_closed" if day.exit < flow.at else "day_open"
        if day.own != "none":
            return "day_" + day.own
    if flow.sold:
        return "sold"
    require(flow.occupied and previous is not None, "unexplained evening displacement")
    return "held_late" if previous.cap < flow.at else "held_due" if previous.cap == flow.at else "held"


def evenings(tables, flow, dates, output):
    ref = tables["REF118"]["evening"]
    for p in H:
        require(ref.equals(tables[p]["evening"]), "evening source mismatch")
    by_date = {}
    for row in flow.itertuples(index=False):
        key = row.p, row.i, row.at.normalize(), row.route
        require(key not in by_date, "second event")
        by_date[key] = row
    sources = index(ref, "ticker", "day")
    for i in TICKERS:
        prior = {}
        for d in dates:
            signal = sources.get((i, d))
            if signal:
                require(signal.admitted == (signal.reason == "accepted"), "evening reason")
            raw = ("NO_SLICE" if not signal or signal.reason in ("missing", "zero")
                   else "SIGNAL" if signal.admitted else "NO_SIGNAL")
            for p in (*H, "REF118"):
                row = by_date.get((p, i, d, "NIGHT"))
                require((row is not None) == (raw == "SIGNAL"), "evening event")
                if d.weekday() < 5 and p != "REF118":
                    item = by_date.get(("REF118", i, d, "NIGHT"))
                    a, b = (row.own, item.own) if row else ("none", "none")
                    result = cause = "NA"
                    if row:
                        require(a == "none" or b == "none" or a == b, "asymmetric evening execution")
                        if a == b == "filled":
                            result = "BOTH"
                        elif a == "filled":
                            result = "P_ONLY"
                            cause = blocked(item, None, prior.get("REF118"))
                        elif b == "filled":
                            result = "REF_ONLY"
                            cause = blocked(row, by_date.get((p, i, d, "DAY")), prior.get(p))
                        else:
                            result = "NEITHER"
                    output.append((p, i, d, raw, a, b, result, cause))
            for route in ("DAY", "NIGHT"):
                for p in (*H, "REF118"):
                    leg = by_date.get((p, i, d, route))
                    if leg and leg.own == "filled":
                        prior[p] = leg


def regimes(positions):
    close = positions.groupby(["den", "ticker"], sort=False).close.last().unstack().sort_index()
    result = {}
    for d, row in (close.shift(1) / close.shift(21) - 1).iterrows():
        if d.year >= 2015:
            valid = row.dropna()
            result[d] = str(int(np.sign(median(valid)))) if len(valid) >= 9 else "NA"
    return result


def selection(events, trade, regime, dates, out):
    money = {(v.p, v.i, v.d): v.net for v in trade.itertuples()}
    values = defaultdict(list)
    per_date = defaultdict(dict)

    def push(p, side, row):
        d, i = row.entry.normalize(), row.i
        net = money[row.p, i, d]
        out["member"].append((p, part(d), side, i, d, row.at, regime[d], net))
        per_date[p, d, side][i] = net
        for h in (0, row.at.hour):
            for cls in ("ALL", regime[d]):
                values[p, part(d), side, h, cls].append((d, i, net))

    for row in events["DAY"].values():
        if row.own == "filled":
            push("DAY", "D", row)
    for p in Q:
        for (i, at), t in events["T"].items():
            b = events[p][i, at]
            ft, fp = t.free, b.free
            bt, bp = t.own == "filled", b.own == "filled"
            e = ft and fp
            if e and t.g and b.g:
                require(bt == bp, "asymmetric buy")
            if bt and bp:
                require(t.entry == b.entry and t.end == b.end and
                        (t.exit == b.exit or pd.isna(t.exit) and pd.isna(b.exit)), "asymmetric path")
            side = "NONE"
            if e and bt and (bp if p == "BASE" else not b.g):
                side = "U"
                push(p, side, t)
            if e and bp and not t.g:
                side = "V"
                push(p, side, b)
            out["pair"].append((p, i, at, ft, fp, t.g, b.g, bt, bp, e, side))
        for d in dates:
            u, v = per_date[p, d, "U"], per_date[p, d, "V"]
            out["joint"].append((p, d, len(u), len(v), len(u.keys() | v.keys()),
                                 fsum(u.values()), fsum(v.values())))
    for p in (*Q, "DAY"):
        for r in PARTS:
            for h in (0, *range(11, 17)):
                for cls in ("ALL", "-1", "0", "1", "NA"):
                    both = None if p == "DAY" else all(values[p, r, s, h, cls] for s in "UV")
                    for side in ("D" if p == "DAY" else "UV"):
                        group = sorted(values[p, r, side, h, cls])
                        total = fsum(x for _, _, x in group)
                        n = len(group)
                        out["cell"].append((p, r, side, h, cls, n, len({d for d, _, _ in group}),
                                            len({i for _, i, _ in group}), total,
                                            total / n if n else None, both))
