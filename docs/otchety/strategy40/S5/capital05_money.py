"""Fixed notional and separate cash shadow. The full-panel assumptions are checked explicitly."""
from fractions import Fraction as Q

import numpy as np
import pandas as pd

from peer05_engine import BOOKS, FEE
from r05_adapter import PAPERS, TRADE, require
from r05_replay import CASE_ID
from capital05_panel import frame

X = Q(2000, 2001)
WEIGHT = float(X)
REDUCED = ('dni', 'trades', 'rate', 'positions', 'best5_ranking',
           'best5_selected', 'best5_reduced_days')
NIGHT = ('events', 'decisions', 'orders', 'ledger')


def cash(trades):
    """No interest, payouts, transfers, borrowing or liquidation delays in this diagnostic."""
    results = []
    for ticker, series in trades.groupby('ticker'):
        available, last = Q(1), None
        for t in series.sort_values('vhod').itertuples():
            require(pd.notna(t.vyhod) and (last is None or t.vhod > last) and t.vyhod > t.vhod,
                    'cash diagnostic needs separate closed intervals')
            last = t.vyhod
            prior = available
            debit = X*(1+FEE)
            deficit = max(Q(0), debit-prior)
            if not deficit:
                quantity = X / Q(str(t.cena_vhoda))
                available += quantity*Q(str(t.cena_vyhoda))*(1-FEE)-debit
            results.append((ticker, t.vhod, str(prior), not deficit, str(deficit), str(available)))
    return pd.DataFrame(results, columns=['ticker', 'vhod', 'before', 'buy', 'deficit', 'after'])


def reference(role, market):
    if role == 'author':
        import c118_pipeline as impl
    else:
        import c118_independent_pipeline as impl
    result = impl.central_result(market, CASE_ID, years=range(2015, 2022), offset=0)
    return result['views']['primary']['tables'], impl.score_result(result, 'S5')['primary']


def combine(market, book, decisions, ref):
    """Disjoint intraday and evening schedules ONLY. Reject any gap, conflict or censoring."""
    require(book in BOOKS, 'unknown book')
    dates = frame(market)
    orders = decisions.loc[(decisions.book == book.removeprefix('E_')) &
                           (decisions.entry_slot > 0)]
    require(not orders.duplicated(['date', 'ticker']).any(), 'duplicate day order')
    result = {p: np.zeros(len(dates)*55) for p in PAPERS}
    for order in orders.itertuples():
        k, p = order.entry_slot, order.ticker
        j = dates.index(order.date)*55
        require(5 <= k <= 11 and order.date >= TRADE and
                not market['bary'][p].zapret_div.iat[j+k-1], 'day opening unavailable')
        result[p][j+k-1:j+12] = 1.
    if book.startswith('E_'):
        require(len(ref['orders']) == len(ref['trades']) == 119 and
                ref['orders'].status.eq('filled').all(), 'night fixture count')
        for p, trades in ref['trades'].groupby('ticker'):
            b, daytime = market['bary'][p], result[p]
            expected = np.zeros(len(b))
            for t in trades.itertuples():
                start, end = b.vremya.searchsorted([t.vhod, t.vyhod])
                require(start % 55 == 50 and end == start+8 and not b.zapret_div.iat[start]
                        and not daytime[start-4:end+1].any(), 'unexpected overlap or rollover')
                expected[start:end] = 1.
            observed = ref['positions'].loc[ref['positions'].ticker == p, 'position'].to_numpy()
            require(np.array_equal(observed, expected), 'unexplained evening position')
            daytime += expected
    return result


def author(market, binary):
    from c104_book import assemble, transition_table
    from c100_reproduce import metrics
    weights = {p: pos*WEIGHT for p, pos in binary.items()}
    tables = assemble(market, weights)
    tables['transitions'] = transition_table(market, weights)
    scores = metrics(market, dict(dni=tables['dni'], sdelki=tables['trades']), 'S5')
    return tables, scores


def independent(market, binary):
    from c107_independent_book import assemble, best5_tables
    from c107_independent_metrics import metrics
    tables = assemble(market, binary)
    del tables['events']
    tables['transitions'] = tables.pop('ledger')
    for key, columns in [('dni', ['net', 'eksp', 'oborot', 'komissiya']),
                         ('positions', ['position']), ('trades', ['ves', 'rezultat']),
                         ('transitions', ['old_x', 'x', 'delta_x', 'fee'])]:
        tables[key][columns] *= WEIGHT
    tables.update(best5_tables(tables['dni'], tables['trades']))
    return tables, metrics(market, tables, 'S5')


def evaluate(role, market, book, decisions, ref):
    binary = combine(market, book, decisions, ref)
    tables, scores = (author if role == 'author' else independent)(market, binary)
    tables['cash'] = cash(tables['trades'])
    tables['day'] = decisions.loc[decisions.book == book.removeprefix('E_')].copy()
    if book.startswith('E_'):
        for key in NIGHT:
            tables[key] = ref[key].copy()
        tables['ledger'][['old_x', 'x', 'delta_x', 'fee']] *= WEIGHT
    return tables, scores
