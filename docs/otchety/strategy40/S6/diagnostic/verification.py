"""C131 F169 second implementation. Chronological scalar walk, exact rational ordering."""
from collections import defaultdict
import math
import pandas as pd

from revision_stats_check import PAPERS,YEARS,N,describe,compare,grid,need


def earlier():
    ids = set()
    for number in range(100,129):
        if number in (108,109,111,122,123,127):
            continue
        for strategy in ('S5','S6'):
            size = 3 if number<128 else (2 if strategy=='S5' else 1)
            for i in range(1,size+1):
                key = 'C%d:%s-%d'%(number,strategy,i)
                ids.add(key)
                if number>121:
                    ids.add(key+'~REF118-'+strategy)
    need(len(ids)==156,'original IDs')
    return ids


def aggregate(stream):
    days = None
    axes = {}
    need(sorted(stream)==sorted('C131:'+s+'-S6' for s in 'REF118 BASE LEFT RIGHT OLD DAY T'.split()),
         'seven paths')
    for key in sorted(stream):
        cal = stream[key]['source_calendar'].date
        need(str(cal.dtype)=='datetime64[ns]' and cal.is_monotonic_increasing and cal.is_unique
             and cal.min()>=pd.Timestamp('2014-01-01') and cal.max()<=pd.Timestamp('2021-12-30')
             and cal.eq(cal.dt.normalize()).all(),'calendar domain')
        domain = tuple(d for d in cal if d.year>2014)
        need((days is None or domain==days) and sorted({str(d.year) for d in domain})==YEARS,
             'calendar coverage')
        days = domain
        table = stream[key]['dni']
        need(str(table.net.dtype)=='float64' and len(table)==len(PAPERS)*len(days),'panel extent')
        points = table.sort_values(['den','ticker'])[['den','ticker','net']].itertuples(index=False,name=None)
        year,name = defaultdict(list),defaultdict(list)
        for day in days:
            for ticker in PAPERS:
                d,t,x = next(points)
                need((d,t)==(day,ticker) and math.isfinite(x),'key or value')
                year[str(d.year)].append(x)
                name[t].append(x)
        y = [math.fsum(year[i]) for i in YEARS]
        p = [math.fsum(name[i]) for i in PAPERS]
        need(abs(math.fsum(y)-math.fsum(p))<=2e-12,'axis totals')
        axes[key] = y+p
    return axes,days


def report(rows,current,mark,side):
    need(len(rows)==169,'hypotheses')
    result = {}
    for key,v in rows.items():
        rec = describe(v)
        for which in ['Y','P']:
            rec[which]['mass'] = [abs(m) for m in rec[which]['values']]
        for metric,field in [('highest','values'),('largest','mass')]:
            data = rec['Y'][field]
            selected = max(data)
            rec['Y'][metric] = {year:drop for year,drop,x in zip(YEARS,rec['Y']['drop'],data) if x==selected}
        result[key] = rec
        mark(side,'axes',key)
    grids = {}
    for b in [7,4]:
        grids[f'B{b}'] = grid(result,b)
        mark(side,'B'+str(b),'all')
    if current is not None:
        need(type(current) is int and current>=N+16,'search count')
        for g in grids.values():
            for r in g['rows'].values():
                r['current'] = min(g['L'],current*r['n'])
                r['current_floor'] = min(g['L'],current*2**r['x'].count(0))
    return dict(rows=result,grids=grids)


def evaluate(old,streams,n,mark=lambda *args:None):
    raw = {}
    packed = dict(N0=N,N=n,raw=raw)
    calendars = []
    for side in 'AB':
        raw[side],days = aggregate(streams[side])
        calendars.append(days)
        previous = old[side]['rows']
        need(set(previous)==earlier(),'legacy IDs')
        vectors = {k:[v for field in ('Y','P') for v in x[field]['values']] for k,x in previous.items()}
        for k,r in raw[side].items():
            vectors[k] = list(map(lambda x:x/17,r))
        t = 'C131:T-S6'
        for k in raw[side]:
            if k!=t:
                vectors[t+'~'+k.split(':')[1]] = [vectors[t][j]-vectors[k][j] for j in range(24)]
        packed[side] = report(vectors,n,mark,side)
    need(calendars[0]==calendars[1],'calendar mismatch')
    for k in raw['A']:
        need(all(math.isclose(x,y,abs_tol=2e-12,rel_tol=0.) for x,y in zip(raw['A'][k],raw['B'][k])),
             'branch divergence')
    packed['differences'] = compare(packed['A'],packed['B'])
    return packed
