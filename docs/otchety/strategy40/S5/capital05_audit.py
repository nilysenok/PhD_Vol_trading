"""Reconcile persisted fixture results, never a strategy callback."""
import math

import numpy as np
import pandas as pd

from capital05_money import FEE, NIGHT, REDUCED, WEIGHT, cash
from r05_adapter import END, PAPERS, TRADE, require
from r05_replay import EPS, parity


def close(a, b):
    np.testing.assert_allclose(a, b, atol=EPS, rtol=0., equal_nan=False)


def portfolio(tables):
    from c_pokazateli import ryad_portfelya
    return ryad_portfelya(tables['dni'], tables['rate'].set_index('date').rate,
                           (TRADE, END), list(PAPERS))


def compare_books(a, b):
    from c118_compare import numeric
    x, y = a[0], b[0]
    numeric(a[1], b[1], 'book')
    require(set(x) == set(y), 'role tables')
    maximum = 0.
    for name in sorted(x):
        left, right = x[name], y[name]
        cols = set(left)
        if name == 'transitions':
            cols.remove('reason')  # C104 and C107 use different labels for a transition.
        require(cols <= set(right) and len(left) == len(right), 'table schema '+name)
        for k in sorted(cols):
            first, second = left[k], right[k]
            if k in ('net','eksp','rezultat','komissiya','oborot','fee'):
                close(first, second)
                maximum = max(maximum, np.max(np.abs(first.to_numpy()-second.to_numpy()), initial=0.))
            else:
                pd.testing.assert_series_equal(first, second, check_exact=True, check_dtype=False,
                                               obj=name+'.'+k)
    return float(maximum)


def audit_book(tables, score):
    from c107_independent_metrics import metrics
    from c118_compare import numeric
    from c107_independent_book import best5_tables
    days, trades, moves = (tables[k] for k in ('dni','trades','transitions'))
    pos = tables['positions']
    require(len(pos) == 49555 and set(pos.ticker) == set(PAPERS) and len(days) == 901
            and len(moves) == len(trades)*2 and np.isin(pos.position, [0., WEIGHT]).all()
            and not pos.loc[pos.vremya < TRADE, 'position'].any(), 'complete panel')
    close(moves.fee, np.abs(moves.delta_x)*float(FEE))
    close(math.fsum(days.komissiya), math.fsum(moves.fee))
    close(math.fsum(days.komissiya), .001*WEIGHT*len(trades))
    close(math.fsum(days.net), math.fsum(trades.rezultat))
    close(trades.rezultat, WEIGHT*(np.log(trades.cena_vyhoda / trades.cena_vhoda)-.001))
    close(trades.ves, WEIGHT)
    for k, expected in best5_tables(days, trades).items():
        pd.testing.assert_frame_equal(tables[k], expected, check_exact=True)
    pd.testing.assert_frame_equal(tables['cash'], cash(trades), check_exact=True)
    market = dict(stavka=tables['rate'].set_index('date').rate, bumagi=list(PAPERS))
    numeric(metrics(market, tables, 'S5'), score, 'reconstructed')
    rp = portfolio(tables)
    close(rp.total, rp.r + (1.-rp.e)*rp.kr/365.*rp.cal)
    return dict(n=len(trades), fees=math.fsum(days.komissiya)/17, net=math.fsum(rp.r),
                active=int((rp.e > 0).sum()), blocked=int((~tables['cash'].buy).sum()),
                removed=score['removed_best5'], sharpe=score['sharpe_ew'], w5=score['without_best5'])


def size_only(ref, modified):
    scale = {'ledger': ['old_x', 'x', 'delta_x', 'fee'], 'positions':['position'],
             'dni': ['net','eksp','oborot','komissiya'], 'trades':['rezultat','ves']}
    scale['best5_reduced_days'] = scale['dni']
    scale['best5_selected'] = scale['best5_ranking'] = scale['trades']
    for name in (*NIGHT, *REDUCED):
        a,b = ref[name], modified[name]
        require(len(a) == len(b), 'changed schedule '+name)
        for col in a:
            if col == 'prichina':
                continue  # REF's cap is retained in the executed ledger.
            if col in scale.get(name, []):
                close(b[col], WEIGHT*a[col])
            else:
                pd.testing.assert_series_equal(a[col], b[col], check_exact=True, check_dtype=False,
                                               obj='REF '+name+'.'+col)
    origin, small = portfolio(ref), portfolio(modified)
    for key in ('r', 'e', 'excess'):
        close(small[key], WEIGHT*origin[key])
    close(small.total - origin.kr*origin.cal/365., WEIGHT*origin.excess)
    pd.testing.assert_frame_equal(modified['ledger'][['ticker','bar','timestamp','x','fee']],
                                  modified['transitions'][['ticker','bar','timestamp','x','fee']],
                                  check_exact=True, check_dtype=False)


def contribution(a, b):
    def keyed(trades):
        data = {(t.ticker, t.vhod.normalize(), t.vhod.hour >= 18): t
                for t in trades.itertuples()}
        require(len(data) == len(trades), 'ambiguous campaign')
        return data
    x,y = keyed(a['trades']), keyed(b['trades'])
    common = sorted(x.keys() & y.keys())
    added, lost = sorted(x.keys()-y.keys()), sorted(y.keys()-x.keys())
    moved = [k for k in common if x[k].vhod != y[k].vhod or x[k].vyhod != y[k].vyhod]
    def gross(t):
        return WEIGHT*math.log(t.cena_vyhoda/t.cena_vhoda)/17.
    same, timing = (math.fsum(gross(x[k])-gross(y[k]) for k in common if (k in moved) == flag)
                    for flag in (False, True))
    gain, loss = math.fsum(gross(x[k]) for k in added), math.fsum(gross(y[k]) for k in lost)
    fees = (math.fsum(a['dni'].komissiya)-math.fsum(b['dni'].komissiya))/17
    p,q = portfolio(a), portfolio(b)
    net = math.fsum(p.r-q.r)
    residual = net-(same+timing+gain-loss-fees)
    close(residual, 0.)
    idle = math.fsum((q.e-p.e)*p.kr/365.*p.cal)
    close(math.fsum(p.excess-q.excess), net+idle)
    return dict(common=len(common), moved=len(moved), added=len(added), lost=len(lost),
                price=same, timing=timing, gain=gain, loss=loss, fees=fees, net=net,
                idle_rate=idle, idle_dates=int(((p.e == 0) & (q.e > 0)).sum()),
                residual=residual)


def compare(plan, role1, role2):
    ref = [next(role1), next(role2)]
    match = parity((*ref[0], {}), (*ref[1], {}))
    summary, kept = {}, {}
    maximum = 0.
    for name in plan[1:]:
        books = [next(role1), next(role2)]
        maximum = max(maximum, compare_books(*books))
        for (tables, score), (base, _) in zip(books, ref):
            row = audit_book(tables, score)
            if name == 'E_REF':
                size_only(base, tables)
            elif name.startswith('E_'):
                for key in NIGHT:
                    pd.testing.assert_frame_equal(tables[key], evening[key], check_exact=True,
                                                  check_dtype=False)
        if name == 'E_REF':
            evening = {k:books[0][0][k] for k in NIGHT}
        kept[name] = {k:books[0][0][k] for k in ('trades','dni','rate')}
        summary[name] = row
    pairs = [('A','AD'), ('B','BP'), ('C','CQ'), ('AD','AI'), ('C','CM'), ('CM','AI')]
    pairs += [('E_'+x,'E_'+y) for x,y in pairs]
    pairs.extend((x,'E_REF') for x in kept if x.startswith('E_') and x != 'E_REF')
    return dict(books=summary, max_delta=maximum, ref=match, ref_sharpe=ref[0][1]['sharpe_ew'],
                ref_w5=ref[0][1]['without_best5'],
                contrasts={a+'-'+b:contribution(kept[a], kept[b]) for a,b in pairs})
