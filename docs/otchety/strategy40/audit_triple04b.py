"""Fourth triad, exact decomposition on six signed public summaries only."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import os
import re
import sys

from audit_c131 import HERE, demand
from audit_triple03 import source, delete, YEARS, PARTS, NAMES, BOOKS, EPS

SOURCES = {
    '605': ('S6/study05','8dc7bf12979bcfca3829e6db2b285bc22be2c6f600f699315683f9b394d94cee',17,'REF',844),
    '506': ('S5/report06/published506_R_01','f8685f5ecf8946270e1685211fc70c88d5f53dd54cbc14baeb8df53e96a05d0a',1,'E_REF',973),
    '606': ('S6/study06','ececb059b19f3558e2f063955228881e7037642fbe02c57b9d1d81179f897371',17,'REF',844)
}
PREFIX='3e08bc984387cb07cac0c609bc0f3294e13c328181cf80e77923fc7e1d047ed8'
LABELS={'605':('A','B','C'),'506':BOOKS,'606':BOOKS}
CODE = ('audit_triple04b.py','audit_triple04.py','audit_triple03.py','audit_c131.py','audit_s504_totals.py','audit_retry505.py')


def prepare(root,pin,unit,reference,buys,books):
    year_table,totals=source(root,pin,unit)
    names=(reference,*books)
    def name(r):
        return r['book' if unit==1 else 'p']
    def amount(r,k):
        return Fraction(str(r[k]))/unit
    selected=[r for r in year_table if name(r) in names]
    grid={(name(r),str(r['year']),r['t']):amount(r,'net') for r in selected}
    demand(len(grid)==len(selected) and set(grid)==set(product(names,YEARS,NAMES)),'119 cells per book')
    index={}
    for row in totals:
        label=row['label' if unit==1 else 'key']
        kind=row['group' if unit==1 else 'field']
        if name(row) not in names or kind not in ('year','part','total' if unit==1 else 'all'):
            continue
        key=(name(row),str(label))
        demand(key not in index,'duplicated interval')
        index[key]=row
    periods={'R':YEARS,**PARTS,**{y:[y] for y in YEARS}}
    demand(set(index)==set(product(names,periods)),'intervals')
    demand(Fraction(str(index[reference,'R']['buy']))==buys,'evening count')
    fees={}
    for (book,part),entry in index.items():
        total=sum(grid[book,y,t] for y,t in product(periods[part],NAMES))
        demand(abs(total-amount(entry,'net'))<EPS,'published money')
        if part in YEARS:
            fees[book,part]=amount(entry,'fee')
    return grid,fees


def cross(grid,fees,ref,key,years):
    delta = {(y,t):grid[key,y,t]-grid[ref,y,t] for y,t in product(years,NAMES)}
    total,year,share,pairs = delete(delta,years,NAMES)
    fee = {y:fees[key,y]-fees[ref,y] for y in years}
    gross = {y:n+fee[y] for y,n in year.items()}
    y,t = max(pairs,key=pairs.get)
    return dict(net=str(total),fee=str(sum(fee.values())),gross=str(sum(gross.values())),
                negative=sum(n<0 for n in year.values()),years=len(year),
                profitable_symbols=sum(x>0 for x in share.values()),positive_gross=sum(n>0 for n in gross.values()),
                negative_deletions=sum(x<0 for x in pairs.values()),count=len(pairs),
                best_drop=[y,t,str(pairs[y,t])],max_year=str(max(year.values())),
                annual={k:[str(v),str(fee[k])] for k,v in year.items()})


def audit(emit):
    baseline = {}
    counts = Counter()
    for label,(folder,pin,unit,ref,count) in SOURCES.items():
        grid,fees = prepare(HERE/folder,pin,unit,ref,count,LABELS[label])
        baseline[label] = tuple(grid[ref,y,t] for y,t in product(YEARS,NAMES))
        for key,(part,years) in product(LABELS[label],PARTS.items()):
            row = cross(grid,fees,ref,key,years)
            for k in ('negative','years','positive_gross','negative_deletions','count'):
                counts[k] += row[k]
            emit('CHECKED',study=label,book=key,part=part,**row)
    demand(all(abs(x-y)<EPS for x,y in zip(baseline['605'],baseline['606'])),'reference drift')
    demand(counts['years']==63 and counts['count']==1071,'support')
    return dict(counts)


def run(attempt):
    demand(attempt=='02','attempt ID')
    demand(sha256((HERE/'triple04_01.jsonl').read_bytes()).hexdigest()==PREFIX,'previous STOP')
    with (HERE/f'triple04_{attempt}.jsonl').open('x') as out:
        def emit(event,**values):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **values), sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        pins={p:sha256((HERE/p).read_bytes()).hexdigest() for p in CODE}
        emit('START',previous=PREFIX,books=LABELS,inputs=SOURCES,code=pins,columns=['ticker_year','days/S6','slices/S5'])
        try:
            result = audit(emit)
            emit('PASS',**result)
            print(result)
        except BaseException as exc:
            emit('STOP',error=type(exc).__name__,reason=str(exc)[:160])
            raise


if __name__=='__main__':
    run(sys.argv[1])
