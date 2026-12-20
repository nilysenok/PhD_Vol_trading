"""Trace the economic identity of the extension in S2 297A and 257A."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_cuts217 import CASES, purchases, stress
from audit_marks179 import payment, reconstruct
from audit_reversal import HERE, registry, require, signed, trace

PINS={257:'222fbe112d6274e62858e3fbf5fcad2d0ce36a4f7e17be605728b4e1a012986e',
      297:'f0a037eb3c5cf53d4271b47ea2a0b666f4c0229b7b0885d82c212c8ade90c36c'}
ARMS={257:'A',297:'A'}


def extensions(a,d):
    require(all(np.array_equal(a[k],d[k]) for k in ('day','j','buy','q','debit','lot','o')),
            'common purchases')
    require(purchases(a)==purchases(d),'same executions')
    same=(a['sell']==d['sell'])
    require(np.array_equal(a['net'][same],d['net'][same]),'unchanged proceeds')
    require(np.all((d['sell'][~same]//54==1)&(a['sell'][~same]//54==4)),'extension')
    return {(r['day'],r['j'],r['buy']):(r,t) for r,t in zip(a[~same],d[~same])}


def reconcile(first,second,bp):
    def contrast(pair,q):
        total=[]
        for row in pair:
            cash,fee=payment(row['x'],q,-bp)
            total.append(cash-fee)
        return total[0]-total[1]
    result={}
    common=first.keys()&second.keys()
    for label,book,other in [('old',first,second),('new',second,first)]:
        figures={'changed_qty':0,'common':0,'size':0,'other':0}
        for key,pair in book.items():
            a,d=pair
            q=int(a['q'])
            gain=contrast(pair,q)
            require(gain==a['net']-d['net'],'increment')
            if key not in common:
                figures['other']+=gain
                continue
            require(all(x[k]==y[k] for x,y in zip(pair,other[key]) for k in ('sell','x','o')),
                    'same prices and ownership')
            q2=int(other[key][0]['q'])
            paired=contrast(pair,min(q,q2))
            figures['changed_qty']+=int(q!=q2)
            figures['common']+=paired
            figures['size']+=gain-paired
        result[label]=dict(figures,n=len(book))
    require(result['old']['common']==result['new']['common'],'matched gains')
    return dict(result,shared=len(common))


def audit(log):
    refs={}
    for n,pin in PINS.items():
        rows=list(map(json.loads,signed(HERE/f'cuts{n}_01.jsonl',pin).splitlines()))
        leaders,=[r for r in rows if r['event']=='COHORT' and tuple(r['modes'])==CASES
                  and r['field']=='stock']
        require(rows[-1]['event']=='PASS' and str(n)+'A' in leaders['also_vs_control'],'selection')
        refs.update({(r['key'],r['mode']):r for r in rows if r['event']=='DETAIL'})
    inputs={}
    dates=None
    for n,row,journal,source in registry(297):
        if n not in ARMS:
            continue
        folder,pins=trace(row,journal,source)
        log('SOURCE',n=n,id=folder.name,arm=ARMS[n],pins=pins)
        inputs[n]=folder,pins
        with np.load(BytesIO(signed(folder/'signals.npz',pins['signals.npz'])),allow_pickle=False) as data:
            days=data['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
                str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','dates')
        require(dates is None or np.array_equal(days,dates),'aligned sessions')
        dates=days
    require(set(inputs)==set(ARMS),'inputs')
    for mode in CASES:
        books={}
        bp=12 if mode=='b12' else 7 if mode in ('joint','b7') else 2
        for n,(folder,pins) in inputs.items():
            name=mode+'.npz'
            with np.load(BytesIO(signed(folder/name,pins[name])),allow_pickle=False) as data:
                a,d=data['A'],data['D']
            own,active,_=reconstruct(a,bp,dates)
            control,_,_=reconstruct(d,bp,dates)
            record=refs[str(n)+'A',mode]
            require(record['peer']=='D' and stress(own-control,dates)==record['delta'] and
                    sha256(own.tobytes()+active.tobytes()).hexdigest()==record['signature'],'source')
            books[n]=extensions(a,d)
        result=reconcile(books[257],books[297],bp)
        for tag,n in [('old',257),('new',297)]:
            require(sum(result[tag][k] for k in ('common','size','other'))==
                    refs[str(n)+'A',mode]['delta']['cents'],'total')
        log('MATCH',mode=mode,**result)
    log('PASS',books=4*len(CASES))


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch('extension297_[0-9]{2}[.]jsonl',target),'target')
    with (HERE/target).open('x') as f:
        def emit(event,**fields):
            stamp=datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=stamp,**fields),sort_keys=True),file=f,flush=True)
            os.fsync(f.fileno())
        emit('START',prior=PINS,cases=CASES,code={p:sha256((HERE/p).read_bytes()).hexdigest()
             for p in (Path(__file__).name,'audit_cuts217.py','audit_reversal.py','audit_marks179.py')})
        try:
            audit(emit)
            # audit() writes the single terminal record.
        except BaseException as e:
            emit('ERROR',description=str(e)[:200])
            raise
