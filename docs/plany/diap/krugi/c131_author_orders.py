"""C131 author execution. One accepted buy instruction consumes the date."""
import numpy as np
import pandas as pd

from c110_spec import deadline
from c116_orders import START, END, LEDGER, DECISIONS, ORDERS, execution
from c114_votes import STEP
from c131_author_hours import typed, passes

FLAGS = 'ticker source_id route g free occupied sold spent active'.split()
EDGES = 'ticker source_id own_status legacy_status exit_status'.split()
HOUR = pd.Timedelta(hours=1)


def _closed(status, horizon, bound):
    return ('expired' if horizon >= bound else 'pending') if status in ('pending','expired') else status


def _exit(sold, own, cap):
    return 'filled' if sold else ('pending' if own >= cap else 'mark')


def _sides(ticker, e, route, g, occupied, sold, spent):
    # The next decision is always after the previous order window.
    free = not (occupied or sold or spent)
    return (ticker, e.source_id, route, g, free, occupied, sold, spent, False)


def _ref(contexts, tables, horizon, partial):
    positions = execution(contexts, 'S6', tables, horizon)
    for k in ('decisions', 'orders', 'ledger'):
        tables[k] = typed(tables[k])
    flags, edges = [], []
    orders = {r.source_id:r for r in tables['orders'].itertuples()}
    ledger = tables['ledger']
    sells = ledger[ledger.reason == 'cap']
    sale_days = set(zip(sells.ticker, sells.timestamp.dt.normalize()))
    exited = set(sells.source_id)
    for e in tables['events'].itertuples():
        t = e.ticker
        occupied = positions[t][e.bar] > 0
        # The decision precedes a sale at the same timestamp.
        sold = not occupied and (t, e.signal_date) in sale_days
        flags.append(_sides(t, e, 'NIGHT', True, occupied, sold, False))
        if e.source_id not in orders:
            continue
        order = orders[e.source_id]
        times = contexts[t]['bars'].vremya
        own = horizon if partial else times.iloc[-1]+STEP
        local = _closed(order.status, own, e.signal_date+END)
        exit_status = 'none'
        if order.status == 'filled':
            exit_status = _exit(e.source_id in exited, own, deadline(times.iat[order.open_bar], 'S6'))
        edges.append((t, e.source_id, local, order.status, exit_status))
    return positions, flags, edges


def _new(contexts, policy, tables, horizon, partial):
    flags, edges, decisions, orders, ledger = [], [], [], [], []
    positions = {}
    anchors = tables['day_hours'].loc[lambda x: x.anchor]
    masks = {(r.ticker, r.bar): r.b_mask for r in anchors.itertuples()}
    events = tables['events']
    for ticker, ctx in sorted(contexts.items()):
        frame = ctx['bars']
        times = pd.DatetimeIndex(frame.vremya)
        x = positions[ticker] = np.zeros(len(times))
        if not len(times):
            continue
        own = horizon if partial else times[-1]+STEP
        spent_day = None
        last_sale = -1
        for e in events.loc[events.ticker == ticker].itertuples():
            day = e.signal_date
            daily = e.reason == 'day'
            g = passes(policy, masks[ticker, e.bar]) if daily else True
            occupied = x[e.bar] > 0
            sold = 0 <= last_sale <= e.bar and times[last_sale].normalize() == day
            spent = spent_day == day
            flags.append(_sides(ticker, e, 'DAY' if daily else 'NIGHT', g, occupied, sold, spent))
            reason = ('warmup' if day.year < 2015 else 'filter' if not g else
                      'occupied_or_closed_day' if occupied or sold else 'spent' if spent else 'selected')
            decisions.append((ticker, e.source_id, e.bar, e.signal_time, 'source', reason == 'selected', reason))
            if reason != 'selected':
                continue
            spent_day = day
            start, end = (e.signal_time, e.signal_time+STEP) if daily else (day+START, day+END)
            i = int(times.searchsorted(start))
            if i == len(times) or times[i] >= end:
                status, i = _closed('pending', own, end), -1
            else:
                status = 'div' if frame.zapret_div.iat[i] else 'filled'
            orders.append((ticker, e.source_id, e.bar, status, i))
            exit_status = 'none'
            if status == 'filled':
                cap = e.signal_time+HOUR if daily else deadline(times[i], 'S6')
                j = last_sale = int(times.searchsorted(cap))
                exit_status = _exit(j < len(times), own, cap)
                x[i:j] = 1.
                for k, new, why in ((i, 1., 'entry'), (j, 0., 'cap')):
                    if k < len(times):
                        ledger.append((ticker, k, times[k], 1.-new, new, 2*new-1, .0005,
                                       frame.open.iat[k], e.source_id, why, cap))
            edges.append((ticker, e.source_id, status, _closed(status, horizon, end), exit_status))
    for k, rows, columns in [('decisions', decisions, DECISIONS), ('orders', orders, ORDERS),
                             ('ledger', ledger, LEDGER)]:
        tables[k] = typed(pd.DataFrame(rows, columns=columns))
    return positions, flags, edges


def execute(contexts, policy, tables, horizon, partial=False):
    if policy == 'REF118':
        positions, flags, edges = _ref(contexts, tables, horizon, partial)
    else:
        positions, flags, edges = _new(contexts, policy, tables, horizon, partial)
    tables['flags'] = typed(pd.DataFrame(flags, columns=FLAGS))
    tables['edges'] = typed(pd.DataFrame(edges, columns=EDGES))
    return positions
