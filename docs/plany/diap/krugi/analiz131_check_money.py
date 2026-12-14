"""Loss attribution by actual campaigns, with separate financial and purchase clocks."""
from collections import defaultdict, Counter
from itertools import product
from math import fsum

import numpy as np
import pandas as pd

from analiz131_check_schema import LOW, P, HALVES, make, require, half, keyed, agrees
from analiz131_check_flow import equal_path

PARTS = ('R', *HALVES)


def financial(book, tickers, dates):
    """Align the sparse per-paper book to raw union. Never fill a missing observation with a price."""
    pos = book['positions']
    observed = pos.loc[pos.den >= LOW, ['ticker','den','position']]
    require(observed.position.isin([0., 1.]).all(), 'nonbinary position')
    keys = ['ticker', 'den']
    observed = observed.assign(carry=observed.groupby('ticker').position.shift(fill_value=0.))
    path = observed.groupby(keys).agg(mean=('position', 'mean'), start=('carry', 'first'))
    index = pd.MultiIndex.from_product([tickers, dates], names=keys)
    require(set(path.index.get_level_values('den')) == set(dates) and path.index.isin(index).all(), 'book calendar')
    data = book['dni']
    data = data.loc[data.den >= LOW].set_index(keys, verify_integrity=True)
    require(data.index.isin(index).all() and path.index.isin(data.index).all(), 'missing money day')
    need = data[['net','eksp','komissiya','vhody','oborot']]
    require(np.isfinite(need.to_numpy(float)).all() and
            (need[~need.index.isin(path.index)] == 0).values.all(), 'unobserved money')
    expected = np.maximum(path['mean'], path['start'])
    require(np.allclose(need.loc[path.index, 'eksp'], expected, atol=2.e-12, rtol=0), 'exposure')
    rate = book['rate'].set_index('date', verify_integrity=True)['rate'].reindex(dates)
    require(np.isfinite(rate.to_numpy(float)).all(), 'rates')
    aligned = data.reindex(index, fill_value=0.)
    return aligned, rate.to_dict()


def rank_book(book):
    trades = keyed(book['trades'], 'trade_id')
    ranking = keyed(book['best5_ranking'], 'trade_id')
    selected = keyed(book['best5_selected'], 'trade_id')
    require(trades.keys() == ranking.keys(), 'trade ranks')
    order = sorted(trades, key=lambda k: (-trades[k].rezultat, trades[k].vhod, trades[k].ticker))
    n = max(1, round(.05*len(order))) if order else 0
    require(set(order[:n]) == selected.keys(), 'selected list')
    for num, key in enumerate(order, 1):
        a, b = trades[key], ranking[key]
        require(b.rank == num and b.removed == (num <= n), 'rank position')
        require((a.ticker,a.vhod,a.rezultat) == (b.ticker,b.vhod,b.rezultat), 'rank linkage')
        if key in selected:
            chosen = selected[key]
            require((chosen.ticker,chosen.vhod,chosen.rezultat,chosen.rank,chosen.removed) ==
                    (a.ticker,a.vhod,a.rezultat,num,True), 'removed trade linkage')
    return ranking


def link(book, filled):
    """Ensure one campaign covers a financial date at most once per instrument."""
    rank = rank_book(book)
    evidence = keyed(book['trades'], 'ticker', 'vhod')
    costs, opening = defaultdict(list), Counter()
    require(len(evidence) == len(filled), 'trade count')
    mapped = {}
    for key, row in filled.items():
        i, at = key
        require(key in evidence, 'trade missing')
        raw = evidence[key]
        require(raw.vyhod == row.exit or (pd.isna(raw.vyhod) and pd.isna(row.exit)), 'trade exit')
        assigned = rank[raw.trade_id,]
        d = at.normalize()
        opening[i, d] += 1
        costs[i, d].append(.0005)
        if pd.notna(row.exit):
            costs[i, row.exit.normalize()].append(.0005)
        require((i,d) not in mapped, 'two buys on date')
        mapped[i,d] = row, raw.rezultat, assigned.rank, bool(assigned.removed)
    return mapped, opening, costs


def interval(net):
    path = np.cumsum(np.asarray(net, dtype=np.float64))
    distance = path - np.maximum.accumulate(path)
    bottom = int(distance.argmin())
    peak = int(path[:bottom+1].argmax())
    return peak, bottom, float(distance[bottom])


def reduce_one(p, book, tickers, dates, filled, dd_dates):
    frame, rates = financial(book, tickers, dates)
    mapped, opening, costs = link(book, filled)
    counts = (frame.net < 0).groupby(level='den').sum().to_dict()
    daily, risks, trades, totals = [], [], [], []
    days = {d: (d-dates[j-1]).days if j else 1 for j,d in enumerate(dates)}
    bytrade = defaultdict(list)
    amounts = defaultdict(list)
    for i in tickers:
        own = frame.loc[i]
        a, b, dd = interval(own.net)
        edges = (dates[a], dates[b]) if dd else (None, None)
        dd_dates[p, i] = edges
        sync_values = []
        buy, route, state, last = None, None, None, None
        for j, row in enumerate(own.itertuples()):
            d = row.Index
            if (i,d) in mapped:
                require(buy is None, 'simultaneous campaigns')
                campaign = mapped[i,d][0]
                buy, route = d, campaign.route
                state = 'OPEN' if pd.isna(campaign.exit) else 'CLOSED'
                last = dates[-1] if state == 'OPEN' else campaign.exit.normalize()
            require(row.vhody == opening[i,d] and row.oborot == len(costs.get((i,d), ())), 'turnover')
            agrees(row.komissiya, fsum(costs.get((i,d), ())), 'day fee')
            rf = row.eksp*rates[d]*days[d]/365
            x = row.net-rf
            inside = bool(dd) and a < j <= b
            sync = row.net if inside and counts[d] >= 3 else 0.
            sync_values.append(sync)
            daily.append((p,i,d,buy,route,row.net,row.komissiya,row.eksp,rf,x,counts[d],inside,sync))
            if buy is None:
                require(row.net == row.eksp == row.komissiya == 0, 'unassigned income')
                continue
            bytrade[i,buy].append((d,row.net,row.komissiya,x))
            for key in product(('R',half(d)), ('ALL',route), ('ALL',state)):
                amounts[key].append((0,0.,0.,0.,x))
            if d == last:
                buy = route = state = last = None
        require(buy is None, 'unknown end')
        risks.append((p,i,*edges,dd,fsum(x for x in sync_values if x > 0),
                      fsum(x for x in sync_values if x < 0),fsum(sync_values),edges != dd_dates['REF118',i]))
    for (i,d), (row, net, rank, removed) in mapped.items():
        rows = bytrade[i,d]
        fee = fsum(x[2] for x in rows)
        state = 'OPEN' if pd.isna(row.exit) else 'CLOSED'
        agrees(fsum(x[1] for x in rows), net, 'trade income')
        agrees(fee, .0005 if state == 'OPEN' else .001, 'trade fee')
        k = 0. if removed else net
        x1,x2 = (fsum(x[3] for x in rows if half(x[0]) == r) for r in HALVES)
        trades.append((p,i,d,row.route,row.entry,row.exit,net,fee,rank,removed,k,x1,x2))
        for key in product(('R',half(d)), ('ALL',row.route), ('ALL',state)):
            amounts[key].append((1,net,fee,k,0.))
    for key in product(PARTS, ('DAY','NIGHT','ALL'), ('CLOSED','OPEN','ALL')):
        records = amounts[key]
        totals.append((p,*key,sum(x[0] for x in records),*(fsum(x[j] for x in records) for j in range(1,5))))
    return daily, risks, trades, totals


def contrasts(trades, amounts, paths):
    match, delta = [], []
    principal = trades['T']
    for p in P:
        if p == 'T':
            continue
        counter = trades[p]
        effects = defaultdict(list)
        for key in sorted(principal.keys() | counter.keys()):
            i, d = key
            t, c = principal.get(key), counter.get(key)
            common = 0.
            u, v = t.k if t else 0., c.k if c else 0.
            if t and c:
                if t.route == c.route:
                    require(equal_path(paths['T'][i,t.entry], paths[p][i,c.entry]), 'different common path')
                    agrees(t.net, c.net, 'common money')
                    agrees(t.fee, c.fee, 'common cost')
                    kind = 'COMMON'
                    common = t.net*(int(c.removed)-int(t.removed))
                    u = v = 0.
                else:
                    kind = t.route+'_'+c.route
            else:
                kind = 'T_ONLY' if t else 'P_ONLY'
            match.append((p,i,d,kind,t.removed if t else None,c.removed if c else None,common,u,v))
            for r in ('R', half(d)):
                effects[r].append((common,u,v))
        for r in PARTS:
            a = amounts['T',r,'ALL','ALL']
            b = amounts[p,r,'ALL','ALL']
            x,y,z = [fsum(row[j] for row in effects[r]) for j in range(3)]
            agrees(a.k-b.k, x+y-z, 'K decomposition')
            delta.append((p,r,a.x-b.x,a.k-b.k,x,y,z))
    return dict(match=make('match', match), delta=make('delta', delta))


def monetary(books, flow, tickers, dates):
    paths = {p: {} for p in P}
    for row in flow.itertuples(index=False):
        if pd.notna(row.entry):
            require((row.i,row.entry) not in paths[row.p], 'duplicate entry')
            paths[row.p][row.i,row.entry] = row
    dd_dates = {}
    records = {name: [] for name in ('daily','risk','trade','amount')}
    for p in ('REF118', *P[:-1]):
        result = reduce_one(p, books[p], tickers, dates, paths[p], dd_dates)
        for group, part in zip(records.values(), result):
            group.extend(part)
    out = {k: make(k, rows) for k,rows in records.items()}
    trades = {p:{} for p in P}
    for row in out['trade'].itertuples(index=False):
        trades[row.p][row.i,row.d] = row
    out.update(contrasts(trades, keyed(out['amount'], 'p','r','route','state'), paths))
    return out
