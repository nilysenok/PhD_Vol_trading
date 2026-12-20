"""C131 F169. Date-major aggregation and signed integer comparisons. No file IO."""
from math import fsum
import numpy as np
import pandas as pd

from revision_stats_author import (margin,quantize,changes,grid,require,P,Y,N,EARLY,LATE,SIX)

POLICIES = ('T','REF118','BASE','LEFT','RIGHT','OLD','DAY')
NEW = ['C131:'+s+'-S6' for s in POLICIES]


def legacy_keys():
    keys = set()
    for c in EARLY+LATE:
        for s in SIX:
            if c==128 and s not in ('S5-1','S5-2','S6-1'):
                continue
            keys.add(f'C{c}:{s}')
            if c in LATE:
                keys.add(f'C{c}:{s}~REF118-{s[:2]}')
    require(len(keys)==156,'legacy family')
    return keys


def cells(book):
    days = pd.DatetimeIndex(book['source_calendar'].date)
    require(days.tz is None and not days.hasnans and days.is_unique and days.is_monotonic_increasing
            and days.normalize().equals(days) and days.min()>=pd.Timestamp('2014-01-01')
            and days.max()<=pd.Timestamp('2021-12-30'),'calendar')
    dates = days[days.year>=2015]
    require(sorted(set(dates.year.astype(str)))==Y,'year coverage')
    d = book['dni']
    require(d.den.isin(dates).all() and d.ticker.isin(P).all() and d.net.dtype==np.dtype(float)
            and not d.duplicated(['den','ticker']).any() and np.isfinite(d.net).all(),'daily records')
    target = pd.MultiIndex.from_product([dates,P],names=['den','ticker'])
    path = d.set_index(['den','ticker']).net.sort_index()
    require(path.index.equals(target),'incomplete trading axis')
    panel = path.to_numpy().reshape(len(dates),len(P))
    annual = [fsum(panel[dates.year==int(y)].ravel()) for y in Y]
    ticker = [fsum(panel[:,j]) for j in range(len(P))]
    require(abs(fsum(annual)-fsum(ticker))<=2e-12,'inconsistent axes')
    return annual+ticker,dates


def inputs(books):
    require(set(books)==set(NEW),'seven books')
    results = {}
    calendar = None
    for k in NEW:
        results[k],dates = cells(books[k])
        require(calendar is None or calendar.equals(dates),'new calendar')
        calendar = dates
    return results,calendar


def axes(v):
    y = v[:7]
    left,right = margin(y),margin(v[7:])
    for r in (left,right):
        r['mass'] = list(map(abs,r['values']))
    for name,vec in (('highest',y),('largest',left['mass'])):
        left[name] = {Y[i]:left['drop'][i] for i,x in enumerate(vec) if x==max(vec)}
    return dict(Y=left,P=right,q=list(map(quantize,y)),halves=[fsum(y[:4]),fsum(y[4:])])


def branch(old,unweighted,n,mark,side):
    require(set(old)==legacy_keys() and set(unweighted)==set(NEW),'F169 identity')
    values = {k:o['Y']['values']+o['P']['values'] for k,o in old.items()}
    for k in NEW:
        values[k] = [v/17 for v in unweighted[k]]
        if k!=NEW[0]:
            values[NEW[0]+'~'+k[5:]] = [a-b for a,b in zip(values[NEW[0]],values[k])]
    require(len(values)==169 and all(len(v)==24 for v in values.values()),'fixed family')
    rows = {}
    for k,v in sorted(values.items()):
        rows[k] = axes(v)
        mark(side,'axes',k)
    grids = {}
    for b in (7,4):
        completed = []
        g = grid(rows,b,completed)
        require(completed==sorted(rows),'missing row')
        for t in g['rows'].values():
            if n is not None:
                t.update(current=min(g['L'],n*t['n']),current_floor=min(g['L'],n<<t['zeros_grid']))
        grids[f'B{b}'] = g
        mark(side,'B'+str(b),'all')
    return dict(rows=rows,grids=grids)


def evaluate(old,streams,n,mark=lambda *args:None):
    a,d = inputs(streams['A'])
    b,e = inputs(streams['B'])
    require(d.equals(e) and (n is None or type(n) is int and n>=N+16),'coverage')
    for k in NEW:
        require(max(abs(l-r) for l,r in zip(a[k],b[k]))<=2e-12,'unweighted branch delta')
    left = branch(old['A']['rows'],a,n,mark,'A')
    right = branch(old['B']['rows'],b,n,mark,'B')
    return dict(A=left,B=right,raw=dict(A=a,B=b),differences=changes(left,right),N0=N,N=n)
