"""Descriptive comparisons of stored S2 fills. No new signals, selection or trades."""
from collections import Counter
import csv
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

from audit_reversal import HERE, S2, ledger, require, signed, trace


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


def corr(x,y):
    # Signed integer sums keep exact zeros when a series is constant.
    n = len(x)
    a,b = list(map(int,x)),list(map(int,y))
    xx,yy = [n*sum(v*v for v in z)-sum(z)**2 for z in (a,b)]
    if not xx or not yy:
        return None
    return (n*sum(u*v for u,v in zip(a,b))-sum(a)*sum(b))/math.sqrt(xx*yy)


def audit(emit):
    with (S2/'RESULTS.csv').open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==40,'incomplete')
    journal = list(map(json.loads,(S2/'journal.jsonl').read_text().splitlines()))
    positions, daily, focus, dates = {}, {}, {}, None
    for i,r in enumerate(rows,58):
        require(r['report']==f'REPORT{i}.md' and int(r['round'])==i-57,'round')
        folder,pins = trace(r,journal)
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
        emit('SOURCE',round=i,source=folder.name,sha=pins['base.npz'],calendar=pins['signals.npz'])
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
        if size and shared>=size*.99 and rho is not None and rho>=.99:
            counts['near'] += 1
            emit('NEAR',pair=[i,j],rho=rho,union=size,shared=shared)
    require(counts['pairs']==7140,'coverage')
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


def run(target):
    require(re.fullmatch(r'overlap_[0-9]{2}\.jsonl',target),'path')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            t = datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=t,**fields),sort_keys=True,allow_nan=False),
                  file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=digest(Path(__file__)),base=digest(HERE/'audit_reversal.py'),
             results=digest(S2/'RESULTS.csv'),cutoff='2021-12-30')
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:250])
            raise


if __name__=='__main__':
    run(sys.argv[1])
