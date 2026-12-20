"""Reconcile both long legs from stored S2-166 executions, in cents and actual slot order."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_reversal import HERE, ledger, registry, require, signed, trace


def reconstruct(parts,size):
    cash = np.zeros((size,17),dtype=np.int64)
    active = np.zeros_like(cash,dtype=bool)
    sales = {}
    repeats = {}
    for i,leg in enumerate(parts):
        night = i==0
        for r in leg[leg['q']>0]:
            d,j,b,s = (int(r[k]) for k in ('day','j','buy','sell'))
            require(0<=d<size and 0<=j<17 and 0<=b<54 and b<s<108 and
                    (s>=54)==night and r['side']==1 and not r['partial'],'leg')
            value = int(r['credit'])-int(r['debit'])-int(r['fee'])
            require(value==r['net'] and (night or r['next_net']==0),'cash or settlement')
            key = d,j
            if active[key]:
                require(not night and key in sales and key not in repeats and
                        sales[key]==1 and sales[key]<b,'overlapping intraday positions')
                repeats[key] = value
            active[key] = True
            cash[key] += value-int(r['next_net'])
            if night:
                require(d+1<size and not active[d+1,j],'night overlap')
                sales[d+1,j] = s-54
                cash[d+1,j] += int(r['next_net'])
                active[d+1,j] = True
    require(int(active.sum())==len(sales)+sum(int((p['q']>0).sum()) for p in parts)-len(repeats),
            'double-counted activity')
    return cash,active,repeats


def audit(emit):
    _,r,journal,folder = next(item for item in registry(166) if item[0]==166)
    root,pins = trace(r,journal,folder)
    scenarios = sorted(k[:-10] for k in pins if k.endswith('_parts.npz'))
    require(len(scenarios)==11 and {'base','late','b7','joint'}<=set(scenarios),'scenarios')
    emit('SOURCE',run=root.name,pins=pins)
    with np.load(BytesIO(signed(root/'signals.npz',pins['signals.npz']))) as f:
        days = f['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[0])=='2015-03-27'
            and str(days[-1])=='2021-12-30','calendar')
    def load(name):
        return np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False)
    for scenario in scenarios:
        with load(scenario+'.npz') as books,load(scenario+'_parts.npz') as legs:
            night,regular,reentry = legs['C0'],legs['B1'],legs['C1']
            for field in ('day','j','q','debit','credit','fee','sell','net','next_net'):
                require(np.array_equal(legs['B0'][field],night[field]),'overnight difference')
            saved = {}
            for key,second in [('B',regular),('C',reentry)]:
                cash,active,extra = reconstruct([night,second],len(days))
                settled,mask = ledger(books[key],len(days))
                require(np.array_equal(cash,settled) and np.array_equal(active,mask),'daily reconciliation')
                saved[key] = cash,active,extra
            b,used,empty = saved['B']
            c,combined,extra = saved['C']
            require(not empty and np.array_equal(used,combined),'unexpected change of active days')
            increments = np.zeros_like(c)
            for key,amount in extra.items():
                increments[key] = amount
            require(np.array_equal(c-b,increments),'cash change beyond reentries')
            early = sum(int(days[d]<np.datetime64('2019-01-01')) for d,_ in extra)
            emit('RECONCILED',scenario=scenario,active=int(used.sum()),before=int(b.sum()),
                 after=int(c.sum()),delta=int(increments.sum()),counts=[early,len(extra)-early],
                 carry=int((night['q']>0).sum()))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'reentry166_[0-9]{2}\.jsonl',target),'target')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            entry = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code={p.name:sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__),HERE/'audit_reversal.py')})
        try:
            audit(log)
        except Exception as exc:
            log('ERROR',reason=str(exc)[:240])
            raise
        log('PASS')
