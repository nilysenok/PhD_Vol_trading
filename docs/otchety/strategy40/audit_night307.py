"""Separate changes in the price of entry across the first night on saved S2 books."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_waiting298 import components, halves, quote

ROUTE = 'TUABC'
WINDOW = np.datetime64('2019-01-01')


def ordered(b):
    series = b[np.lexsort((b['j'], b['trigger_day']))]
    require(len(set(zip(series['trigger_day'], series['j'])))==len(b),'duplicate reservation')
    return series


def same_reservations(a,b):
    require(all(np.array_equal(a[k],b[k]) for k in ('trigger_day','j')),'reservations')


def check_sales(a,b):
    same_reservations(a,b)
    both = (a['q']>0)&(b['q']>0)
    def slot(x):
        return 54*x['day'][both].astype(int)+x['sell'][both]
    require(np.array_equal(slot(a),slot(b)) and
            np.array_equal(a['x'][both],b['x'][both]),'different sale')


def steps(groups,late):
    """Keep the original executed size cap across all times and selected scenarios."""
    legs = [books[k] for books,bp in groups.values() for k in ROUTE]
    for b in legs:
        same_reservations(legs[0],b)
    q = np.minimum.reduce([b['q'] for b in legs])
    over = np.logical_or.reduce([b['over_in']|b['over_out'] for b in legs])
    lot = np.lcm.reduce([np.maximum(1,b['lot'].astype(np.int64)) for b in legs])
    require((lot>0).all(),'lot')
    common = q-q%lot
    out = {}
    for key,units in [('all',q),('lots',common),('clean',np.where(over,0,common))]:
        effects = {}
        for mode,(books,bp) in groups.items():
            prices = {k:quote(books[k],units,bp) for k in ROUTE}
            pairs = {a+b:prices[a]-prices[b] for a,b in zip(ROUTE,ROUTE[1:])}
            require(np.array_equal(sum(pairs.values()),prices['T']-prices['C']),'route sum')
            pairs.update(TC=prices['T']-prices['C'],UC=prices['U']-prices['C'])
            effects[mode] = {k:halves(v,late) for k,v in pairs.items()}
        out[key] = dict(count=halves(units>0,late),changed=halves(units!=q,late),effects=effects)
    return out


def compare(books,bp,delay,days,report):
    first = books['T']
    origin = first['trigger_day'].astype(int)
    require(len(origin)==1100 and origin.min()>=0 and origin.max()+4<len(days),'origin')
    late = days[origin]>=WINDOW
    years = days.astype('datetime64[Y]')
    buy_at = dict(T=first['buy']-delay,D=first['buy']-delay,U=46,A=1,B=2,C=8)
    require(np.isin(buy_at['T'],range(10,44,3)).all(),'first hour')
    for a,b in combinations(books.values(),2):
        check_sales(a,b)
    output = {}
    for k,b in books.items():
        fill = b['q']>0
        actual = b['day'].astype(int)
        require(np.array_equal(actual,origin+int(k in 'ABC')),'appointment')
        require(np.all(b['buy']==buy_at[k]+delay),'hour')
        require(np.all((b['due'][fill]+54*(actual-origin)[fill])==224),'deadline')
        require(np.all(b['sell'][fill]==b['due'][fill]),'late sale')
        require(np.all(b['lot'][fill]>0) and np.all(b['q'][fill]%b['lot'][fill]==0),'filled lots')
        if k!='D':
            require(np.all(b['guard'][fill]>=b['o'][fill]) and
                    np.array_equal(b['q'][fill],b['posted'][fill]),'posted')
        cash,_,_ = reconstruct(b,bp,days)
        require(int(cash.sum())==round(report['arms'][k]['net']*100),'cash')
        ref = report['extra'][k]
        masks = [np.ones(len(b),bool),fill,fill&(books['U']['q']>0)]
        shifts = {}
        for field,skip in [('years',years[origin]!=years[actual]),
                           ('halves_crossed',late!=(days[actual]>=WINDOW))]:
            counts = [int((m&skip).sum()) for m in masks]
            require(ref[field]==counts,field)
            shifts[field] = counts
        output[k] = dict(shifts,entries=halves(fill,late))
        if k in 'ABC':
            for other,target in [('U',ref),('T',ref['original'])]:
                parts = components(b,books[other],bp,late)
                require(parts['paired_raw']==target['shared'],'pairs')
                for term in ('quote','size','plus','minus'):
                    require(parts[term]==[round(x*100) for x in target[term]],term)
                output[k][other] = parts
    return output,late


def audit(log):
    [(num,row,journal,folder)] = [r for r in registry(307) if r[0]==307]
    root,pins = trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    def load(name):
        return signed(root/name,pins[name])
    with np.load(BytesIO(load('signals.npz')),allow_pickle=False) as signals:
        days = signals['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report = json.loads(load('summary.json'))
    require(report['number']==num and set(report['scenarios'])==set(SCENARIOS),'scope')
    groups = {}
    for mode in SCENARIOS:
        bp = 12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay = int(mode in ('late','joint'))
        with np.load(BytesIO(load(mode+'.npz')),allow_pickle=False) as raw:
            books = {k:ordered(raw[k]) for k in ROUTE+'D'}
        controls,late = compare(books,bp,delay,days,report['scenarios'][mode])
        groups[mode] = books,bp
        log('MATCH',mode=mode,controls=controls,**steps({mode:groups[mode]},late))
    log('LAG',**steps({m:groups[m] for m in ('base','late')},late))
    log('PASS',scenarios=len(groups),books=(len(ROUTE)+1)*len(groups))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'night307_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            entry = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='307: equal units from the first shock to the next morning',
             code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
                   ('audit_night307.py','audit_waiting298.py','audit_exits200.py',
                    'audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
