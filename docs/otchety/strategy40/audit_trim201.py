"""Reconstruct the two sales and the A-minus-D cash bridge using saved fills only."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import cents, payment, split
from audit_reversal import HERE, ledger, registry, require, signed, trace
from fractions import Fraction


def check_row(r,control,bp,delay):
    q,lot,n = (int(r[k]) for k in ('q','lot','trim_q'))
    require(q>=lot>0 and q%lot==0 and 0<=n<q,'size')
    day,slot = divmod(int(r['trim_sell']),54)
    if n:
        require(n==q//(2*lot)*lot and 1<=day<=4 and slot<=52 and
                r['trim_due']==54*day+46+delay and r['trim_due']<=r['trim_sell']
                and not r['trim_miss'],'partial')
        require(r['trim_sell']==control['sell'] and r['trim_price']==control['x']
                and r['trim_bars']==control['future_bars'][day-1]
                and r['trim_bars']<=r['future_bars'][day-1],'sale identity')
        first,fee1 = payment(r['trim_price'],n,-bp)
    else:
        require(not any(r[k] for k in ('trim_price','trim_sell','trim_bars')),'no fill')
        require(q==lot or (r['sell']==control['sell'] and r['x']==control['x']),'control')
        first,fee1 = 0,0
    require(r['due']==278 and 278<=r['sell']<=322,'last sale')
    last,fee2 = payment(r['x'],q-n,-bp)
    cost,fee0 = payment(r['o'],q,bp)
    require((cost,first,first+last,fee0,fee1,fee2,fee0+fee1+fee2)==
            tuple(r[k] for k in ('debit','trim_credit','credit','fee_buy','trim_fee',
                                 'fee_final','fee')),'cash components')
    # Value the remaining shares at each close. The first receipt enters cash once.
    remaining = [q-n if n and t>=day else q for t in range(5)]
    values = [cents(Fraction(str(p))*size) for p,size in zip(r['marks'][:5],remaining)]
    changes = np.diff(np.array([cost+fee0,*values,last-fee2],dtype=np.int64))
    changes[day] += first-fee1
    require(changes.sum()==r['net'] and np.array_equal(changes[1:],r['future_net'][:5])
            and r['next_net']==changes[1:].sum(),'daily settlement')
    return changes


def audit(emit):
    _,row,journal,folder = next(z for z in registry(201) if z[0]==201)
    root,pins = trace(row,journal,folder)
    emit('SOURCE',run=root.name,pins=pins)
    def raw(name):
        return BytesIO(signed(root/name,pins[name]))
    report = json.loads(raw('summary.json').read())
    with np.load(raw('signals.npz'),allow_pickle=False) as data:
        days = data['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    for mode in SCENARIOS:
        with np.load(raw(mode+'.npz'),allow_pickle=False) as books:
            a,d = books['A'],books['D']
        bp = 12 if mode=='b12' else 7 if mode in ('joint','b7') else 2
        cash,_ = ledger(a,len(days))
        control,_ = ledger(d,len(days))
        require(all(np.array_equal(a[k],d[k]) for k in ('day','j','q','o','buy','debit','fee_buy')),
                'different purchases')
        filled = a['q']>0
        part = a['trim_q']>0
        require(not part[~filled].any(),'unfunded sale')
        expected = np.zeros_like(cash)
        for r,peer in zip(a[filled],d[filled]):
            day,j = int(r['day']),int(r['j'])
            expected[day:day+6,j] += check_row(r,peer,bp,int(mode in ('joint','late')))
        require(np.array_equal(cash,expected),'calendar')
        out = report['scenarios'][mode]
        for label,flow in [('A',cash),('D',control)]:
            require(round(out['arms'][label]['net']*100)==flow.sum(),'summary')
        early = days[a['day']]<np.datetime64('2019-01-01')
        counts = [int((part&m).sum()) for m in (early,~early)]
        require(counts==out['extra']['A']['reduced'],'parts')
        delta = a['net']-d['net']
        require(delta.sum()==(cash-control).sum(),'difference')
        emit('CHECKED',scenario=mode,bought=int(filled.sum()),trim=counts,
             extra=int(delta[part].sum()),other=int(delta[~part].sum()),
             net=split(cash,days),increment=split(cash-control,days))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'trim201_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in ('audit_trim201.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(log)
            log('PASS')
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise
