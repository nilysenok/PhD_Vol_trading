"""Reconcile saved S2 orders, marks and actual settlement in 190–200."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_marks179 import reconstruct
from audit_reversal import HERE, registry, require, signed, trace

SCENARIOS = 'base late b7 b12 half joint m50 m100 part25 high lot10'.split()


def deadlines(data, number, delay):
    a = data[data['q']>0]
    same = a['sell']<54
    require(np.array_equal(a['status'],np.where(same,'recover','carry')),'status')
    requested = np.zeros(len(a),bool)
    if number>=197:
        requested = a['early_due']!=0
        require((a['early_due'][requested]==51+delay).all() and
                not a['early_miss'][~requested].any(),'early order')
        require(np.array_equal(same,requested & ~a['early_miss']) and
                (a['early_due'][same]==a['due'][same]).all(),'early fill')
    require(not same.any() or number in (197,198),'unexpected same-day exit')
    h = a['sell']//54
    require((a['due'][~same]>=54).all() and (a['mark']==a['marks'][:,0]).all()
            and (a['next_bars']==a['future_bars'][:,0]).all(),'carry fields')
    end = np.arange(10)>=h[:,None]
    require(not a['marks'][end].any() and not a['future_bars'][end].any(),'after liquidation')
    return dict(fills=len(a),ordered=int(requested.sum()),same=int(same.sum()),
                delayed=int((a['sell']>a['due']).sum()),nights=int(h.sum()))


def audit(emit):
    count = 0
    for n,row,journal,folder in registry(200):
        if n<190:
            continue
        root,pins = trace(row,journal,folder)
        emit('SOURCE',number=n,run=root.name,pins=pins)
        def raw(name):
            return BytesIO(signed(root/name,pins[name]))
        report = json.loads(raw('summary.json').read())
        require(set(report['scenarios'])==set(SCENARIOS),'scenarios')
        with np.load(raw('signals.npz'),allow_pickle=False) as data:
            days = data['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
                str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
        for scenario in SCENARIOS:
            bp = 12 if scenario=='b12' else 7 if scenario in ('b7','joint') else 2
            with np.load(raw(scenario+'.npz'),allow_pickle=False) as books:
                require(set(books.files)==set('ABCD'),'roles')
                for tag in 'ABCD':
                    a = books[tag]
                    receipt = deadlines(a,n,int(scenario in ('late','joint')))
                    cash,active,fills = reconstruct(a,bp,days)
                    reported = report['scenarios'][scenario]['arms'][tag]
                    require(round(reported['net']*100)==cash.sum() and
                            reported['missed_deadline']==receipt['delayed'],'settlement')
                    require(len(fills)==receipt['fills'] and
                            active.sum()==len(fills)+receipt['nights'],'ownership')
                    emit('CHECKED',key=str(n)+tag,scenario=scenario,cents=int(cash.sum()),**receipt)
                    count += 1
    require(count==484,'coverage')
    return count


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'exits200_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in ('audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            log('PASS',books=audit(log))
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise
