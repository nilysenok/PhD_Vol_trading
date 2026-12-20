"""Compare saved executions for overlapping S2 morning and evening rules."""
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
from audit_marks179 import reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_wait185 import CASES

TAGS = {179:'B',218:'A',219:'A',220:'AB'}


def fills(book):
    executed = book[book['q']>0]
    index = {(int(r['day']),int(r['j'])):r for r in executed}
    require(len(index)==len(executed)>0,'duplicate purchase')
    return index


def identical_policy(old,new):
    left,right = map(fills,(old,new))
    require(left.keys()==right.keys(),'purchase set')
    same = larger = total = 0
    for k,a in left.items():
        b = right[k]
        require(all(a[f]==b[f] for f in ('side','buy','o','sell','x','lot')),'execution')
        h = int(a['sell'])//54
        require(np.array_equal(a['marks'][:h],b['marks'][:h]),'valuation prices')
        change = int(b['net'])-int(a['net'])
        if a['q']==b['q']:
            require(change==0 and np.array_equal(a['future_net'],b['future_net']),'same quantity')
            same+=1
        elif a['q']<b['q']:
            larger+=1
        total+=change
    return dict(n=len(left),same=same,larger=larger,smaller=len(left)-larger-same,cents=total)


def overnight(evening,morning):
    old,new = map(fills,(evening,morning))
    extended = {(day+1,j):a for (day,j),a in old.items() if int(a['sell'])//54==5}
    require(new.keys()==extended.keys(),'next session')
    for key,b in new.items():
        a = extended[key]
        require(int(b['sell'])+54==a['sell'] and b['x']==a['x'] and
                np.array_equal(a['marks'][1:5],b['marks'][:4]),'calendar exit')
    remaining = [v for v in old.values() if int(v['sell'])//54!=5]
    require(all(int(v['sell'])//54==1 for v in remaining),'one night')
    return dict(shared=len(extended),other=len(remaining),other_cents=sum(int(v['net']) for v in remaining))


def audit(log):
    dates = None
    checked = {}
    for n,r,journal,src in registry(220):
        if n not in TAGS:
            continue
        path,pins = trace(r,journal,src)
        log('SOURCE',n=n,id=path.name,pins=pins)
        def raw(name):
            return BytesIO(signed(path/name,pins[name]))
        report = json.loads(raw('summary.json').read())
        require(report['number']==n and report['decision']==r['decision'],'round')
        with np.load(raw('signals.npz'),allow_pickle=False) as signals:
            days = signals['days'].astype('datetime64[D]')
        if dates is None:
            dates = days
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and np.array_equal(dates,days)
                and str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
        for mode,bp in CASES.items():
            with np.load(raw(mode+'.npz'),allow_pickle=False) as books:
                for tag in TAGS[n]:
                    b = books[tag]
                    cash,held,_ = reconstruct(b,bp,dates)
                    net = report['scenarios'][mode]['arms'][tag]['net']
                    require(round(net*100)==cash.sum(),'published cash')
                    checked[str(n)+tag,mode] = b,cash,held
    for mode in CASES:
        for origin,repeat in [('218A','219A'),('218A','220A'),('219A','220A'),('179B','220B')]:
            (a,x,old),(b,y,new) = (checked[key,mode] for key in (origin,repeat))
            summary = identical_policy(a,b)
            delta = stress(y-x,dates)
            require(np.array_equal(old,new) and summary['cents']==delta['cents'],'settlement')
            log('MATCH',origin=origin,repeat=repeat,mode=mode,size=summary,delta=delta)
        log('SET',mode=mode,**overnight(checked['220B',mode][0],checked['220A',mode][0]))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'repeated220_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',scope=TAGS,code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
             (Path(__file__).name,'audit_cuts217.py','audit_marks179.py','audit_reversal.py',
              'audit_wait185.py','audit_cuts189.py')})
        try:
            audit(emit)
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:160])
            raise
