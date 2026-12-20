"""Compare saved 179B and 217A on matched quantities. No signals or input history."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_cuts217 import stress
from audit_marks179 import payment, reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_wait185 import CASES

PIN = 'ee77d0a99f310e0e2f22cb739d85aa03c19c2fb5714290422e2ef27d9ba10fef'


def exit_value(row,q,bp):
    received,fee = payment(row['x'],q,-bp)
    return received-fee


def bridge(first,last,dates,bp):
    def indexed(book):
        return {(int(r['day']),int(r['j'])):r for r in book if r['q']>0}
    old,new = map(indexed,(first,last))
    require(old.keys()==new.keys() and old,'different purchases')
    contributions = []
    for (d,j),a in old.items():
        b = new[d,j]
        require(a['buy']==b['buy'] and a['o']==b['o'],'different entry')
        q = int(min(a['q'],b['q']))
        require(q>0 and q%int(a['lot'])==q%int(b['lot'])==0,'quantity')
        same = a['sell']==b['sell']
        require(not same or a['x']==b['x'],'different price at same exit')
        timing = exit_value(b,q,bp)-exit_value(a,q,bp)
        amount = int(b['net'])-int(a['net'])-timing
        require(a['q']!=b['q'] or amount==0,'equal size')
        contributions.append((dates[d],int(same),int(a['q']==b['q']),timing,amount))
    def group(part):
        return dict(n=len(part),same_exit=sum(r[1] for r in part),same_size=sum(r[2] for r in part),
                    timing=sum(r[3] for r in part),quantity=sum(r[4] for r in part))
    cut = np.datetime64('2019-01-01')
    return dict(total=group(contributions),early=group([r for r in contributions if r[0]<cut]),
                late=group([r for r in contributions if r[0]>=cut]))


def audit(emit):
    prior = list(map(json.loads,signed(HERE/'cuts217_01.jsonl',PIN).splitlines()))
    require(prior[-1]['event']=='PASS' and prior[-2]['also_vs_control']==['179B','217A'],'scope')
    verified = {(r['key'],r['mode']):r['own'] for r in prior if r['event']=='DETAIL'}
    records = {}
    for n,r,journal,src in registry(217):
        if n not in (179,217):
            continue
        folder,pins = trace(r,journal,src)
        emit('SOURCE',number=n,run=folder.name,pins=pins)
        with np.load(BytesIO(signed(folder/'signals.npz',pins['signals.npz'])),allow_pickle=False) as data:
            dates = data['days'].astype('datetime64[D]')
        if n==179:
            days = dates
        require(np.array_equal(days,dates) and len(dates)==1709 and np.all(dates[1:]>dates[:-1])
                and str(dates[0])=='2015-03-27' and str(dates[-1])=='2021-12-30','calendar')
        for mode,bp in CASES.items():
            path = mode+'.npz'
            tag = 'B' if n==179 else 'A'
            with np.load(BytesIO(signed(folder/path,pins[path])),allow_pickle=False) as data:
                book = data[tag]
            cash,_,_ = reconstruct(book,bp,dates)
            require(stress(cash,dates)==verified[str(n)+tag,mode],'prior cash')
            records[n,mode] = book,cash
    for mode,bp in CASES.items():
        (a,x),(b,y) = records[179,mode],records[217,mode]
        delta = stress(y-x,dates)
        shared = bridge(a,b,dates,bp)
        t = shared['total']
        require(t['timing']+t['quantity']==delta['cents'],'attribution')
        emit('BRIDGE',mode=mode,by_entry=shared,by_settlement=delta)


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'shared217_\d\d.jsonl',target),'path')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            r = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(r,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',prior=PIN,scope='179B 217A',code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in (Path(__file__).name,'audit_cuts217.py','audit_marks179.py','audit_reversal.py',
                      'audit_wait185.py','audit_cuts189.py')})
        try:
            audit(log)
            log('PASS')
        except BaseException as e:
            log('ERROR',description=str(e)[:160])
            raise
