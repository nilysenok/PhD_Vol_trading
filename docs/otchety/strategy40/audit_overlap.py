"""Descriptive comparisons of stored S2 fills. No new signals, selection or trades."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_reversal import HERE, S2, ledger, require, signed, trace, registry, registered


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def keys(book, exact=False):
    """One position per day, name and direction. Exact timing for single-leg cases only."""
    data = {}
    for r in book[book['q']>0]:
        side = int(r['side']) if 'side' in book.dtype.names else 1
        require(side in (-1,1),'side')
        location = (int(r['day']),int(r['j']),side)
        if exact:
            require('partial' not in book.dtype.names or not r['partial'],'multiple exits')
            location += (int(r['buy']),int(r['sell']),float(r['o']),float(r['x']))
        require(location not in data,'duplicate position')
        data[location] = int(r['net'])
    return data


def comparison(a,b):
    common = a.keys() & b.keys()
    return dict(n=[len(a),len(b)],shared=len(common),
                common_cents=[sum(x[k] for k in common) for x in (a,b)],
                only_cents=[sum(x[k] for k in x.keys()-common) for x in (a,b)],
                equal_net=sum(a[k]==b[k] for k in common))


def fills(book, parts, days):
    """Keep simultaneous duplicate legs. Reconcile both the entry ledger and settlement dates."""
    # S2-163 and 166A use the same archive format even for an undivided order.
    # A sole record is sufficient only when it reproduces the book verbatim.
    require(len(parts)>=2 or (len(parts)==1 and parts[0].dtype==book.dtype
            and parts[0].shape==book.shape and parts[0].tobytes()==book.tobytes()),'missing legs')
    expected,active = ledger(book,days)
    total = np.zeros_like(expected)
    occupied = np.zeros_like(active)
    orders = Counter()
    for leg in parts:
        require(('future_net' in leg.dtype.names)==('future_net' in book.dtype.names),'leg schema')
        for field in ('day','j'):
            require(np.array_equal(leg[field],book[field]),'misaligned legs')
        cash,mask = ledger(leg,days)
        total += cash
        occupied |= mask
        used = leg['q']>0
        require((leg['side'][used]==book['side'][used]).all(),'side conflict')
        for r in leg[used]:
            require(not r['partial'] and np.isfinite(r['o']) and np.isfinite(r['x'])
                    and min(r['o'],r['x'])>0 and r['sell']>r['buy'],'leg execution')
            key = tuple(int(r[k]) for k in ('day','j','side','buy','sell','q'))
            orders[key+(float(r['o']),float(r['x']))] += 1
    require(np.array_equal(total,expected) and np.array_equal(occupied,active),'settlement by leg')
    for field in ('q','debit','credit','gross','fee','net','next_net'):
        require(np.array_equal(sum(v[field] for v in parts),book[field]),field)
    if 'future_net' in book.dtype.names:
        require(np.array_equal(sum(v['future_net'] for v in parts),book['future_net']),'future_net')
    return orders


def corr(x,y):
    # Signed integer sums keep exact zeros when a series is constant.
    n = len(x)
    a,b = list(map(int,x)),list(map(int,y))
    xx,yy = [n*sum(v*v for v in z)-sum(z)**2 for z in (a,b)]
    if not xx or not yy:
        return None
    return (n*sum(u*v for u,v in zip(a,b))-sum(a)*sum(b))/math.sqrt(xx*yy)


def clusters(positions, daily):
    """Collapse equal sets of opening dates, securities and sides, never equal P&L alone."""
    groups = {}
    for label,values in daily.items():
        if int(values.sum())-int(np.sort(values)[-3:].sum())>0:
            groups.setdefault(frozenset(positions[label]),[]).append(label)
    return list(groups.values())


def audit(emit, stop=97):
    positions, daily, focus, dates = {}, {}, {}, None
    executed = {}
    for i,r,journal,source_dir in registry(stop):
        folder,pins = trace(r,journal,source_dir)
        report = json.loads(signed(folder/'summary.json',pins['summary.json']))
        require(report['number']==i and report['decision']==r['decision'],'record')
        with np.load(BytesIO(signed(folder/'signals.npz',pins['signals.npz']))) as f:
            d = f['days'].astype('datetime64[D]')
        require(len(d)==1709 and np.all(d[1:]>d[:-1]) and str(d[-1])=='2021-12-30'
                and str(d[0])=='2015-03-27' and (dates is None or np.array_equal(d,dates)),'dates')
        dates = d
        with np.load(BytesIO(signed(folder/'base.npz',pins['base.npz']))) as f:
            for tag in 'ABC':
                k = str(i)+tag
                book = f[tag]
                daily[k] = ledger(book,len(dates))[0].sum(axis=1)
                positions[k] = keys(book)
                require(sum(positions[k].values())==daily[k].sum()==
                        round(report['scenarios']['base']['arms'][tag]['net']*100),'cash')
                if k in ('84C','90A','97A'):
                    require(report['spec'][tag][3]!='split','single entry')
                    focus[k] = keys(book,True)
                if report['spec'][tag][3]=='legs':
                    pin = pins['base_parts.npz']
                    with np.load(BytesIO(signed(folder/'base_parts.npz',pin))) as raw:
                        names = sorted(t for t in raw.files if t.startswith(tag))
                        require(names==[tag+str(i) for i in range(len(names))],'leg labels')
                        orders = fills(book,[raw[t] for t in names],len(dates))
                    executed[k] = orders
                    emit('LEGS',key=k,sha=pin,count=len(names),rows=len(positions[k]),
                         fills=sum(orders.values()),distinct=len(orders))
        emit('SOURCE',round=i,source=folder.name,sha=pins['base.npz'],calendar=pins['signals.npz'])
    require(len(daily)==3*(stop-57),'variant count')
    groups = clusters(positions,daily)
    emit('POSITIVE_WITHOUT_TOP3',groups=groups)
    counts = Counter()
    for i,j in combinations(positions,2):
        a,b = positions[i],positions[j]
        size = len(a.keys() | b.keys())
        shared = len(a.keys() & b.keys())
        rho = corr(daily[i],daily[j])
        counts['pairs'] += 1
        counts['undefined'] += int(rho is None)
        counts['same_positions'] += int(bool(size) and size==shared)
        counts['same_daily'] += int(bool(size) and np.array_equal(daily[i],daily[j]))
        if i in executed and j in executed:
            x,y = executed[i],executed[j]
            counts['leg_pairs'] += 1
            counts['same_fills'] += int(bool(x) and x==y)
            if (size and shared==size) or i[:-1]==j[:-1]:
                emit('LEG_PAIR',pair=[i,j],same_positions=bool(size and shared==size),
                     shared=sum((x&y).values()),only=[sum((x-y).values()),sum((y-x).values())])
        if size and shared>=size*.99 and rho is not None and rho>=.99:
            counts['near'] += 1
            emit('NEAR',pair=[i,j],rho=rho,union=size,shared=shared)
    require(counts['pairs']==math.comb(len(daily),2),'coverage')
    for i,j in combinations([group[0] for group in groups],2):
        emit('CALENDAR',pair=[i,j],rho=corr(daily[i],daily[j]),
             loss_dates=int(((daily[i]<0)&(daily[j]<0)).sum()),
             **comparison(positions[i],positions[j]))
    for i,j in combinations(focus,2):
        emit('TIMED',pair=[i,j],rho=corr(daily[i],daily[j]),**comparison(focus[i],focus[j]))
    common = set.intersection(*(set(x) for x in focus.values()))
    for k,data in focus.items():
        best = np.argsort(-daily[k],kind='stable')[:3]
        require(sum(data.values())==sum(daily[k]),'focus')
        emit('FOCUS',key=k,n=len(data),shared=len(common),
             shared_cents=sum(data[v] for v in common),rest_cents=sum(data[v] for v in data.keys()-common),
             best={str(dates[t]):int(daily[k][t]) for t in best})
    emit('PASS',counts=dict(counts))


def run(target,stop=97):
    stem = 'overlap' if stop==97 else 'overlap'+str(stop)
    require(97<=stop and tuple(registered(stop)) and re.fullmatch(stem+r'_[0-9]{2}\.jsonl',target),'path')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            t = datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=t,**fields),sort_keys=True,allow_nan=False),
                  file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=digest(Path(__file__)),base=digest(HERE/'audit_reversal.py'),
             results=digest(S2/'RESULTS.csv'),last=stop,cutoff='2021-12-30')
        try:
            audit(emit,stop)
        except BaseException as e:
            emit('ERROR',error=str(e)[:250])
            raise


if __name__=='__main__':
    require(len(sys.argv) in (2,3),'output [last round]')
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)==3 else 97)
