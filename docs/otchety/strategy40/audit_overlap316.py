"""Separate future and observable overlap in the saved S2-316 executions."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_waiting298 import components, halves


def span(r):
    start=54*int(r['day'])
    i,j=start+int(r['buy']),start+int(r['sell'])
    require(i<j,'holding period')
    return i,j


def chronology(x,y):
    # X ends at 11:10 and always enters before the earliest evening decision.
    early={}
    for b in y:
        i,j=span(b)
        group=early.setdefault(int(b['j']),[])
        require((not group or group[-1][1]<=i) and i%54<=44 and j%54==8,'X clock')
        group.append((i,j))
    marks=[]
    for a in x:
        i,j=span(a)
        require(i%54>=46 and j%54==8,'evening clock')
        overlaps=[k for k,m in early.get(int(a['j']),[]) if i<m and k<j]
        # An X holding may end while the evening trade is still open, followed by another X.
        known=any(k<i for k in overlaps)
        future=any(k>i for k in overlaps)
        same=any(k//54==i//54 for k in overlaps)
        marks.append((known,future,same))
    known,future,same=np.asarray(marks,dtype=bool).reshape((-1,3)).T
    return dict(today=same,prior=known&~same,later=~known&future,none=~known&~future)


def classify(x,y,late,saved,bp):
    masks=chronology(x,y)
    require(np.all(sum(m.astype(int) for m in masks.values())==1),'partition')
    free=masks['none']
    require(halves(free,late)==saved['other'] and
            halves(np.where(free,x['net'],0),late)==[round(v*100) for v in saved['rest']]
            and int((~free).sum())==saved['shared']
            and int(x['net'][~free].sum())==round(saved['attained']*100),'overlap report')
    day=masks['today']
    index={(r['day'],r['j']):i for i,r in enumerate(y)}
    left=x[day]
    ix=[index[r['day'],r['j']] for r in left]
    right=y[np.asarray(ix,dtype=int)]
    require(len(index)==len(y) and all(np.array_equal(left[k],right[k]) for k in ('sell','x')),
            'sold together')
    parts=components(left,right,bp,late[day])
    for key in ('quote','size'):
        require(parts[key]==[round(z*100) for z in saved['price'][key]],key)
    require(parts['paired_raw']==saved['price']['paired_raw'],'same day count')
    result={'comparison':parts}
    for key,mask in masks.items():
        result[key]=dict(count=halves(mask,late),cents=halves(np.where(mask,x['net'],0),late))
    return result


def audit(log):
    [(num,row,journal,folder)]=[r for r in registry(316) if r[0]==316]
    root,pins=trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    def buf(name):
        return BytesIO(signed(root/name,pins[name]))
    with np.load(buf('signals.npz'),allow_pickle=False) as signals:
        days=signals['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report=json.load(buf('summary.json'))
    require(report['number']==num and set(report['scenarios'])==set(SCENARIOS),'scope')
    for mode in SCENARIOS:
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay=int(mode in ('late','joint'))
        saved=report['scenarios'][mode]
        with np.load(buf(mode+'.npz'),allow_pickle=False) as raw:
            books={k:raw[k] for k in 'XABC'}
        for k,b in books.items():
            cash,_,_=reconstruct(b,bp,days)
            require(int(cash.sum())==round(saved['arms'][k]['net']*100),'net')
            books[k]=b[b['q']>0]
        for k,slot in zip('ABC',(46,49,51)):
            a=books[k]
            require((a['buy']==slot+delay).all(),'late window')
            late=days[a['day']]>=np.datetime64('2019-01-01')
            detail=classify(a,books['X'],late,saved['extra'][k],bp)
            log('MATCH',mode=mode,arm=k,**detail)
    log('PASS',scenarios=len(SCENARIOS),books=4*len(SCENARIOS))


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch(r'overlap316_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='S2 316: when was the first overlap with X observable?',
             code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
                   ('audit_overlap316.py','audit_waiting298.py','audit_exits200.py',
                    'audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
