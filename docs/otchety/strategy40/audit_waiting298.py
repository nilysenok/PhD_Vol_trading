"""Audit realised entry timing on the common support of the saved 298 books."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import payment, reconstruct
from audit_reversal import HERE, registry, require, signed, trace

KEYS = 'TABC'


def ledgers_match(books):
    base = books[0]
    for b in books:
        require(all(np.array_equal(b[k],base[k]) for k in ('day','j')),'ordered reservations')
        filled = b['q']>0
        require(np.array_equal(b['q'][filled],b['posted'][filled]) and
                np.all(b['o'][filled]<=b['guard'][filled]), 'quantity or guard')
    for b in books[1:]:
        paired = (base['q']>0)&(b['q']>0)
        require(all(np.array_equal(b[k][paired],base[k][paired]) for k in ('sell','x')),
                'unmatched sale')


def quote(book,units,bp):
    return np.array([sum(payment(o,q,bp)) if q else 0
                     for o,q in zip(book['o'],units)],dtype=np.int64)


def halves(x,late):
    return [int(x[~late].sum()),int(x[late].sum())]


def components(x,y,bp,late):
    q = np.minimum(x['q'],y['q'])
    price = quote(y,q,bp)-quote(x,q,bp)
    delta = x['net']-y['net']
    added = np.where(y['q']==0,x['net'],0)
    missing = np.where(x['q']==0,y['net'],0)
    size = np.where(q>0,delta-price,0)
    require(np.array_equal(delta,price+size+added-missing),'difference')
    fields = dict(paired_raw=q>0,quote=price,size=size,plus=added,minus=missing,net=delta)
    return {k:halves(v,late) for k,v in fields.items()}


def support(groups,late):
    """Match all four decisions across each scenario, without joining two exit schedules."""
    all_books = [b for books,bp in groups.values() for b in books]
    require(all(all(np.array_equal(b[k],all_books[0][k]) for k in ('day','j'))
                for b in all_books),'cohort mismatch')
    q = np.minimum.reduce([b['q'] for b in all_books])
    clean = ~np.logical_or.reduce([b['over_in']|b['over_out'] for b in all_books])
    result = {}
    for label,units in [('all',q),('clean',np.where(clean,q,0))]:
        effects = {}
        for mode,(books,bp) in groups.items():
            first,*later = [quote(b,units,bp) for b in books]
            effects[mode] = {k:halves(first-v,late) for k,v in zip(KEYS[1:],later)}
        result[label] = dict(count=halves(units>0,late),effects=effects)
    return result


def audit(log):
    [(n,row,journal,folder)] = [r for r in registry(298) if r[0]==298]
    root,pins = trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    with np.load(BytesIO(signed(root/'signals.npz',pins['signals.npz'])),allow_pickle=False) as signals:
        days = signals['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report = json.loads(signed(root/'summary.json',pins['summary.json']))['scenarios']
    require(set(report)==set(SCENARIOS),'scenario coverage')
    groups = {}
    for mode in SCENARIOS:
        bp = 12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay = int(mode in ('late','joint'))
        name = mode+'.npz'
        with np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False) as raw:
            books = [raw[k] for k in KEYS]
        ledgers_match(books)
        first = books[0]
        require(len(first)==1100,'reservations')
        late = days[first['day']]>=np.datetime64('2019-01-01')
        h = first['buy']-delay
        pairs = {}
        for k,b,expected in zip(KEYS,books,[h,h+6,46,51]):
            cash,_,_ = reconstruct(b,bp,days)
            require(int(cash.sum())==round(report[mode]['arms'][k]['net']*100),'portfolio settlement')
            active = b['q']>0
            require(np.all((b['buy']==expected+delay)[active]) and
                    np.isin(h[active],range(10,44,3)).all(),'purchase time')
            if k=='T':
                continue
            fields = components(b,first,bp,late)
            for key,vals in fields.items():
                if key!='net':
                    scale = 1 if key=='paired_raw' else 100
                    require(vals==[round(v*scale) for v in report[mode]['extra'][k][key]],key)
            pairs[k] = fields
        groups[mode] = books,bp
        log('MATCH',mode=mode,pairs=pairs,**support({mode:groups[mode]},late))
    log('LAG',**support({k:groups[k] for k in ('base','late')},late))
    log('PASS',scenarios=len(groups),books=len(KEYS)*len(groups))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'waiting298_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='298 protected entries at equal quantities on shared dates',code={
            p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_waiting298.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
