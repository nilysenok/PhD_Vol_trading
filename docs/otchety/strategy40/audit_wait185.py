"""Attribute the change between saved S2 controls on their common original signals."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_marks179 import payment, reconstruct, split
from audit_reversal import HERE, registry, require, signed, trace


CASES = dict(base=2, late=2, b7=7, b12=12, joint=7)


def load(n,folder,pins,emit):
    def raw(name):
        return BytesIO(signed(folder/name,pins[name]))
    with np.load(raw('signals.npz'),allow_pickle=False) as data:
        days = data['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report = json.loads(raw('summary.json').read())
    offset=n-184
    result = {}
    for mode,bp in CASES.items():
        with np.load(raw(mode+'.npz'),allow_pickle=False) as data:
            book=data['D']
            cash,active,executed = reconstruct(book,bp,days)
            require(round(report['scenarios'][mode]['arms']['D']['net']*100)==cash.sum(),'pnl')
            events={(int(r['day'])-offset,int(r['j'])):r for r in book}
            trades={k:r for k,r in events.items() if r['q']>0}
            entry=(8 if offset else 46)+int(mode in ('late','joint'))
            require(len(trades)==len(executed) and all(r['buy']==entry and r['due']+54*offset==278
                    for r in trades.values()),'entry or deadline')
            emit('CONTROL',key=str(n)+'D',mode=mode,signals=len(events),bought=len(trades),
                 booked=int(active.sum()),settled=split(cash,days))
            result[mode]=(set(events),trades,cash)
    return days,result


def shared_effect(left,right,bp):
    q=min(int(left['q']),int(right['q']))
    require(left['x']==right['x'] and left['sell']==right['sell']+54,'different liquidation')
    return sum(payment(left['o'],q,bp))-sum(payment(right['o'],q,bp))


def audit(emit):
    books={}
    for n,r,journal,src in registry(185):
        if n<184:
            continue
        folder,pins=trace(r,journal,src)
        emit('SOURCE',n=n,id=folder.name,pins=pins)
        dates,books[n]=load(n,folder,pins,emit)
        if n==184:
            days=dates
        require(np.array_equal(days,dates),'distinct calendar')
    for mode,bp in CASES.items():
        (a,x,old),(b,y,new)=(books[n][mode] for n in (184,185))
        require(a==b,'different original signals')
        shared=set(x)&set(y)
        delay={k:shared_effect(x[k],y[k],bp) for k in shared}
        timing=sum(delay.values())
        size=sum(int(y[k]['net']-x[k]['net']) for k in shared)-timing
        added=sum(int(y[k]['net']) for k in y.keys()-shared)
        lost=sum(int(x[k]['net']) for k in x.keys()-shared)
        require(timing+size+added-lost==new.sum()-old.sum(),'attribution')
        early=sum(v for (d,j),v in delay.items() if days[d]<np.datetime64('2019-01-01'))
        emit('DELTA',mode=mode,shared=len(shared),added=len(y)-len(shared),lost=len(x)-len(shared),
             timing=timing,early=early,late=timing-early,size=size,new_only=added,old_only=lost,
             change=split(new-old,days))


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch(r'wait185_[0-9]{2}\.jsonl',target),'output name')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',scope='184D/185D development controls only',code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in (Path(__file__).name,'audit_marks179.py','audit_reversal.py')})
        try:
            audit(log)
            log('PASS')
        except BaseException as exc:
            log('ERROR',error=str(exc)[:220])
            raise
