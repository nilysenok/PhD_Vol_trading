"""Saved-source alignment, time of availability and observed comparisons."""
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import product
from math import log, fsum
from statistics import median

import numpy as np
import pandas as pd

from analiz131_check_schema import LOW, HIGH, P, H, Q, HALVES, make, require, half, keyed

EVENING = pd.Timedelta(hours=17, minutes=50)
WINDOW = pd.Timedelta(minutes=30)
REASONS = ('filter', 'occupied_or_closed_day', 'spent', 'div', 'expired', 'pending',
           'filled', 'not_ready', 'no_discount', 'hole')


def calendar(positions):
    # A single last observation per paper and day determines the past regime.
    axis = positions[['ticker','den','vremya','close']].reset_index(drop=True)
    latest = axis.loc[axis.groupby(['ticker','den']).vremya.idxmax(),
                           ['ticker','den','close']]
    matrix = latest.pivot(index='den', columns='ticker', values='close').sort_index()
    require(len(matrix.columns) == 17 and matrix.index.max() < HIGH, 'raw axis')
    labels = {}
    closes = matrix.to_numpy(float)
    require((closes[~np.isnan(closes)] > 0).all() and not np.isinf(closes).any(), 'closes')
    for j, d in enumerate(matrix.index):
        if d < LOW:
            continue
        ratios = []
        if j >= 21:
            ratios = [float(a)/float(b)-1 for a, b in zip(closes[j-1], closes[j-21])
                      if not (np.isnan(a) or np.isnan(b))]
        if len(ratios) < 9:
            labels[d] = 'NA'
        else:
            m = median(ratios)
            labels[d] = str((m > 0) - (m < 0))
    require(labels, 'missing R calendar')
    return tuple(matrix.columns), labels


def daytime(books):
    reference = None
    for p in H+('DAY',):
        table = books[p]['day_hours'].sort_values(['ticker', 'at'], ignore_index=True)
        if reference is None:
            reference = table
        else:
            require(reference.equals(table), 'unequal day_hours')
    require(not reference.duplicated(['ticker', 'at']).any(), 'hour key')
    anchors = set()
    totals, failures = defaultdict(Counter), Counter()
    for row in reference.itertuples(index=False):
        if row.at < LOW:
            continue
        r = half(row.at)
        require(11 <= row.at.hour <= 16 and row.at.floor('h') == row.at
                and 0 <= row.m_mask <= 255 and row.at < HIGH, 'day bounds')
        require(row.anchor == (row.discount and row.m_mask == 255)
                and (row.ready or not row.discount), 'anchor flag')
        if row.anchor:
            anchors.add((row.ticker, row.at))
        else:
            first = 'not_ready' if not row.ready else ('no_discount' if not row.discount else 'hole')
            failures[r, first] += 1
        for mask in (-1, row.m_mask):
            bag = totals[r, row.at.hour, mask]
            bag['reached'] += 1
            bag['ready_flag'] += int(row.ready)
            bag['discount'] += int(row.discount)
            bag['anchor'] += int(row.anchor)
            bag[row.reason] += 1
    require(len(anchors) == len({(i, t.date()) for i, t in anchors}), 'two anchors')
    fields = ['reached', 'ready_flag', 'discount', 'anchor', 'missing', 'zero', 'cold', 'nonpositive']
    rows = [(*key, *(totals[key][f] for f in fields))
            for key in product(HALVES, range(11, 17), range(-1, 256))]
    return make('hours', rows), anchors, failures


def elapsed(end, start):
    if pd.isna(end):
        return None
    span = end-start
    require(span >= pd.Timedelta(0) and span.value % 1_000_000_000 == 0, 'delay')
    return span.value//1_000_000_000


def events(book, policy):
    def lookup(name):
        return keyed(book[name], 'ticker', 'source_id')

    evt, flags, decisions, orders, edges = map(lookup, ('events', 'flags', 'decisions', 'orders', 'edges'))
    entries, exits = {}, {}
    sales = defaultdict(list)
    for record in book['ledger'].itertuples(index=False):
        require(record.reason in ('entry', 'cap') and record.fee == .0005, 'ledger reason or fee')
        kind = entries if record.reason == 'entry' else exits
        key = record.ticker, record.source_id
        require(key not in kind, 'repeated operation')
        kind[key] = record
        if kind is exits:
            sales[record.ticker].append(record.timestamp)
    for sequence in sales.values():
        sequence.sort()
    require(evt.keys() == flags.keys() == decisions.keys(), 'event coverage')
    require(orders.keys() == edges.keys() == {k for k in evt if decisions[k].selected}, 'order coverage')
    require({k for k in edges if edges[k].own_status == 'filled'} == entries.keys()
            and exits.keys() == {k for k in edges if edges[k].exit_status == 'filled'}, 'fill coverage')
    prices = {i: group.set_index('bar')['close'] for i, group in
              book['positions'][['ticker', 'bar', 'close']].groupby('ticker')} if entries else {}
    for key, event in evt.items():
        i, source = key
        at = event.signal_time
        if at < LOW:
            require(not decisions[key].selected, 'warmup order')
            continue
        flags_row = flags[key]
        g, free, occupied, sold, spent, active = (getattr(flags_row, c) for c in
                                                 ('g', 'free', 'occupied', 'sold', 'spent', 'active'))
        route = flags_row.route
        require(route in ('DAY', 'NIGHT') and at < HIGH, 'route')
        n = bisect_left(sales[i], at)
        prior = sales[i][n-1] if n else pd.NaT
        require(free == (not (occupied or sold or spent or active))
                and sold == (n > 0 and prior.date() == at.date())
                and decisions[key].selected == (g and free), 'availability')
        own = legacy = end = 'none'
        if key in edges:
            own, legacy, end = edges[key].own_status, edges[key].legacy_status, edges[key].exit_status
            require(own in ('filled','div','pending','expired') and end in ('none','filled','pending','mark')
                    and (end=='none') == (own!='filled'), 'edge type')
            require(orders[key].status == (legacy if policy == 'REF118' else own), 'order status')
            require(own == legacy or (own, legacy) == ('pending', 'expired'), 'edge mismatch')
        first = decisions[key].reason if key not in orders else own
        require(first in REASONS, 'unexpected decision')
        entry = exit_time = cap = pd.NaT
        gap = None
        if key in entries:
            record = entries[key]
            entry, cap = record.timestamp, record.cap
            require(entry.date() == at.date() and entry < cap, 'entry time')
            gap = log(record.price / float(prices[i].at[event.bar]))
            require(np.isfinite(gap), 'nonfinite entry gap')
            if key in exits:
                exit_time = exits[key].timestamp
        window = at if route == 'DAY' else at+WINDOW
        yield (policy, i, at, source, route, g, free, occupied, sold, spent, active, prior,
               first, own, legacy, entry, exit_time, cap, end, elapsed(entry, at),
               elapsed(entry, window), gap, elapsed(exit_time, cap), elapsed(exit_time, entry))


def slice_status(table):
    statuses = {'missing': 'NO_SLICE', 'zero': 'NO_SLICE', 'none': 'NO_SIGNAL',
                'rejected': 'NO_SIGNAL', 'accepted': 'SIGNAL'}
    return {(i, d): statuses[row.reason] for (i, d), row in keyed(table, 'ticker', 'day').items()
            if d >= LOW}


def cause(blocked, today, previous):
    at = blocked.at
    if today and today.own == 'filled':
        return 'day_closed' if today.exit < at else 'day_open'
    if today and today.own in ('div', 'expired', 'pending'):
        return 'day_'+today.own
    if blocked.sold:
        return 'sold'
    if blocked.occupied and previous:
        return 'held_late' if previous.cap < at else 'held_due' if previous.cap == at else 'held'
    raise ValueError('unexplained evening mismatch')


def nights(books, flows, tickers, dates):
    reference = slice_status(books['REF118']['evening'])
    day, night, prior = {}, {}, {}
    active = {}
    for row in flows.itertuples(index=False):
        key = row.p, row.i, row.at.normalize()
        if row.route == 'DAY':
            day[key] = row
        else:
            require(row.at == key[-1]+EVENING and key not in night, 'night time')
            night[key] = row
            prior[key] = active.get(key[:2])
        if row.own == 'filled':
            active[key[:2]] = row
    require(books['DAY']['evening'].empty and not any(k[0] == 'DAY' for k in night), 'DAY night')
    for p in H:
        require(slice_status(books[p]['evening']) == reference, 'evening slice')
        for d in dates:
            if d.weekday() > 4:
                continue
            for i in tickers:
                key = p, i, d
                base = 'REF118', i, d
                state = reference.get((i, d), 'NO_SLICE')
                require((key in night) == (base in night) == (state == 'SIGNAL'), 'signal mismatch')
                if state != 'SIGNAL':
                    yield (*key, state, 'none', 'none', 'NA', 'NA')
                    continue
                a, b = night[key], night[base]
                if a.free and b.free:
                    require(a.own == b.own and equal_path(a, b), 'evening fill')
                ac, bc = a.own == 'filled', b.own == 'filled'
                reason = 'NA'
                if ac and not bc:
                    reason = cause(b, None, prior[base])
                if bc and not ac:
                    reason = cause(a, day.get(key), prior[key])
                result = 'BOTH' if ac and bc else 'P_ONLY' if ac else 'REF_ONLY' if bc else 'NEITHER'
                yield (*key, state, a.own, b.own, result, reason)


def equal_path(a, b):
    return all((pd.isna(x) and pd.isna(y)) or x == y for x, y in
               [(a.entry, b.entry), (a.exit, b.exit), (a.cap, b.cap), (a.end, b.end)])


def observed(books, tickers, labels):
    hours, anchors, failures = daytime(books)
    flow = make('flow', [item for p in P for item in events(books[p], p)])
    rows = {p: {} for p in H+('DAY',)}
    for row in flow.itertuples(index=False):
        if row.route == 'DAY':
            require(row.p in rows, 'invalid day route')
            rows[row.p][row.i, row.at] = row
    loss = []
    for p, group in rows.items():
        require(group.keys() == anchors, 'missing anchor')
        counts = failures + Counter((half(row.at), row.first) for row in group.values())
        loss.extend((p, r, key, counts[r, key]) for r, key in product(HALVES, REASONS))
    return dict(flow=flow, hours=hours, loss=make('loss', loss),
                night=make('night', list(nights(books, flow, tickers, labels)))), rows


def contrasts(rows, trades, labels):
    net = {(x.p, x.i, x.d): x.net for x in trades.itertuples(index=False)}
    pairs, members, cells, joint = [], [], [], []
    bins = defaultdict(list)
    bydate = defaultdict(dict)

    def store(p, side, row):
        d = row.entry.normalize()
        value = net[row.p, row.i, d]
        members.append((p, half(d), side, row.i, d, row.at, labels[d], value))
        bydate[p, d, side][row.i] = value
        for h, regime in product((0, row.at.hour), ('ALL', labels[d])):
            bins[p, half(d), side, h, regime].append((row.i, d, value))

    for (i, at), t in rows['T'].items():
        day = rows['DAY'][i, at]
        require(t.g == day.g, 'DAY filter mismatch')
        if day.own == 'filled':
            store('DAY', 'D', day)
        for p in Q:
            other = rows[p][i, at]
            e = t.free and other.free
            a, b = t.own == 'filled', other.own == 'filled'
            if e and t.g and other.g:
                require(t.own == other.own and equal_path(t, other), 'common daytime mismatch')
            require(p != 'BASE' or other.g, 'BASE rejection')
            side = 'NONE'
            if e and a and (b if p == 'BASE' else not other.g):
                side = 'U'
                store(p, side, t)
            if e and b and not t.g:
                side = 'V'
                store(p, side, other)
            pairs.append((p, i, at, t.free, other.free, t.g, other.g, a, b, e, side))
    for p in Q+('DAY',):
        sides = ('D',) if p == 'DAY' else ('U', 'V')
        for r, h, regime in product(HALVES, (0, *range(11,17)), ('ALL','NA','-1','0','1')):
            both = None if p == 'DAY' else all(bins[p, r, side, h, regime] for side in sides)
            for side in sides:
                group = bins[p, r, side, h, regime]
                n = len(group)
                total = fsum(x[2] for x in group)
                cells.append((p, r, side, h, regime, n, len({x[1] for x in group}),
                              len({x[0] for x in group}), total, total/n if n else None, both))
        if p in Q:
            for d in labels:
                u, v = bydate[p,d,'U'], bydate[p,d,'V']
                joint.append((p, d, len(u), len(v), len(u.keys() | v.keys()), fsum(u.values()), fsum(v.values())))
    return {k: make(k, rows) for k, rows in zip(('pair','member','cell','joint'), (pairs,members,cells,joint))}
