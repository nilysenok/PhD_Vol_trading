"""Reconcile S2 intraday entry times on common stock-dates and isolate omissions."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_marks179 import payment, reconstruct
from audit_repeated220 import fills
from audit_reversal import HERE, registry, require, signed, trace
from audit_wait185 import CASES

PIN = '7583d145fbdc9c3c6647e9ae9dc0c73857f7f368498bb67502b4f1280a0b1325'


def common(prior,new,bp):
    """For the smaller executed quantity, value only the change in entry."""
    require(prior['sell']==new['sell'] and prior['x']==new['x'],'different sales')
    require(prior['lot']==new['lot'] and np.array_equal(prior['marks'],new['marks']),'mark mismatch')
    quantity = min(int(prior['q']),int(new['q']))
    timing = sum(payment(prior['o'],quantity,bp))-sum(payment(new['o'],quantity,bp))
    scale = int(new['net'])-int(prior['net'])-timing
    if prior['q']==new['q']:
        require(not scale,'unexplained money')
    if prior['buy']==new['buy']:
        require(prior['o']==new['o'] and not timing,'inconsistent price')
    return timing,scale


def compare(prior,new,bp,dates):
    both = set(prior)&set(new)
    added = set(new)-both
    skipped = set(prior)-both
    result = []
    for late in (False,True):
        def in_part(key):
            return bool(dates[key[0]]>=np.datetime64('2019-01-01'))==late
        def total(keys,book):
            return sum(int(book[k]['net']) for k in keys if in_part(k))
        shared = [k for k in sorted(both) if in_part(k)]
        terms = [common(prior[k],new[k],bp) for k in shared]
        timing = sum(t[0] for t in terms)
        scale = sum(t[1] for t in terms)
        extra = total(added,new)
        missed = total(skipped,prior)
        net = total(new,new)-total(prior,prior)
        require(timing+scale+extra-missed==net,'decomposition')
        result.append(dict(common=len(shared),added=sum(map(in_part,added)),skipped=sum(map(in_part,skipped)),
            later=sum(int(new[k]['buy']>prior[k]['buy']) for k in shared),
            earlier=sum(int(new[k]['buy']<prior[k]['buy']) for k in shared),
            timing=timing,scale=scale,new=extra,missed=missed,delta=net))
    return result


def audit(log):
    runs = list(map(json.loads,signed(HERE/'reversal275_01.jsonl',PIN).splitlines()))
    require(runs[-1]['event']=='PASS' and runs[-1]['tests']==657,'previous audit')
    metrics = {row['key']:row['results'] for row in runs if row['event']=='CHECKED'}
    count = 0
    for n,r,journal,folder in registry(275):
        if n<271:
            continue
        root,pins = trace(r,journal,folder)
        names = ['summary.json','signals.npz']+[k+'.npz' for k in CASES]
        log('SOURCE',number=n,run=root.name,pins={k:pins[k] for k in names})
        def raw(name):
            return signed(root/name,pins[name])
        with np.load(BytesIO(raw('signals.npz')),allow_pickle=False) as signals:
            dates = signals['days'].astype('datetime64[D]')
        require(len(dates)==1709 and np.all(dates[1:]>dates[:-1])
                and str(dates[-1])=='2021-12-30','date scope')
        summary = json.loads(raw('summary.json'))
        for mode,bp in CASES.items():
            current = {}
            totals = {}
            with np.load(BytesIO(raw(mode+'.npz')),allow_pickle=False) as books:
                for tag in 'DABC':
                    book = books[tag]
                    cash,active,records = reconstruct(book,bp,dates)
                    price = int(cash.sum())
                    require(round(summary['scenarios'][mode]['arms'][tag]['net']*100)==price,'money')
                    if tag!='D' and mode!='b12':
                        require(metrics[str(n)+tag][mode]['cents']==price,'prior check')
                    entries = fills(book)
                    require(entries.keys()==records.keys() and int(active.sum())==5*len(entries)
                            and all(t['sell']//54==4 for t in entries.values()),'entry or sale')
                    current[tag] = entries
                    totals[tag] = price
                    count+=1
            base = current['D']
            for tag in 'ABC':
                values = compare(base,current[tag],bp,dates)
                require(sum(z['delta'] for z in values)==totals[tag]-totals['D'],'cash identity')
                log('MATCH',key=str(n)+tag,mode=mode,net=totals[tag],control=totals['D'],parts=values)
            if n==271:
                a,b = current['A'],current['B']
                require(not (a.keys()&b.keys()) and (a.keys()|b.keys())==base.keys(),'split')
                for k,v in base.items():
                    x = a[k] if k in a else b[k]
                    require(all(x[field]==v[field] for field in ('buy','sell','o','x')),'execution')
                log('PARTITION',mode=mode,left=len(a),right=len(b),both=len(base),
                    delta=totals['A']+totals['B']-totals['D'])
    require(count==100,'books')
    return count


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'intraday275_[0-9]{2}[.]jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            stamp = datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=stamp,**fields),sort_keys=True,
                             allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',prior=PIN,code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
             (Path(__file__).name,'audit_reversal.py','audit_marks179.py','audit_wait185.py',
              'audit_repeated220.py')})
        try:
            emit('PASS',books=audit(emit))
        except BaseException as e:
            emit('ERROR',description=str(e)[:200])
            raise
