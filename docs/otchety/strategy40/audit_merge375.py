"""Audit r375 from signed outputs only, without replaying market signals."""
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
from audit_reversal import HERE, registry, trace, signed, require


KEYS='ABCTUVW'


def halves(x,late):
    return [int(x[~late].sum()),int(x[late].sum())]


def schedules(m,l):
    require(m.shape==l.shape and m.dtype==l.dtype==bool,'masks')
    both=m&l
    selected=np.zeros_like(m)
    until=np.full(m.shape[1],-1)
    for d,active in enumerate(m|l):
        selected[d]=active&(until<d)
        until[selected[d]]=d+4
    a=np.where(selected,1+l,0)
    b=np.where(selected,2-m,0)
    return dict(A=a,B=b,C=b,T=a,V=b,U=m*1,W=l*2),both&selected


def verify_row(r,index,delay):
    d,j=np.where(index)
    src=index[d,j]
    require(np.array_equal(r['day'],d) and np.array_equal(r['j'],j) and
            np.array_equal(r['origin'],src),'queue')
    require(np.array_equal(r['trigger_day'],d-np.where(src==1,1,4)) and
            np.array_equal(r['release'],d+4),'basis')
    filled=r['q']>0
    require(np.all(r['buy'][filled]==np.where(src[filled]==1,2,8)+delay)
            and np.all(r['sell'][filled]//54<=4),'clock')


def intervals(book):
    for r in book[book['q']>0]:
        d=int(r['day'])
        a=d*54+int(r['buy'])
        z=d*54+int(r['sell'])
        require(a<z,'sale')
        yield d,int(r['j']),a,z,int(r['net'])


def overlaps(w,u,late):
    active={}
    for _,j,start,end,_ in intervals(u):
        active.setdefault(j,[]).append((start,end))
    result=np.zeros((2,3,2),np.int64)
    for d,j,a,z,value in intervals(w):
        times=[s for s,e in active.get(j,[]) if s<z and e>a]
        col=0 if not times else 1 if min(times)<a else 2
        result[int(late[d]),col]+=[1,value]
    return result


def normalized(net,reference,exposure,base):
    # One ratio across both periods, using unrounded published mean exposures.
    require(0<exposure<=100 and 0<base<=100,'exposure')
    scale=min(exposure,base)
    return [round(a*(scale/exposure)-b*(scale/base)) for a,b in zip(net,reference)]


def rivalry(a,b,dual,late):
    d,j=np.where(dual)
    both=dual[b['day'],b['j']]
    require(np.array_equal(a['origin']!=b['origin'],both) and
            np.array_equal(a['buy'][~both],b['buy'][~both]),'priority')
    change=b['net']-a['net']
    require(not change[(~both)&(a['q']==b['q'])].any(),'unchanged position')
    def split(values):
        return halves(values,late[b['day']])
    return dict(rights=halves(np.ones_like(d),late[d]),morning=split(both&(b['q']>0)),
                deferred=split(both&(a['q']>0)),direct=split(change*both),
                other=split(change*~both),other_q=split((~both)&(a['q']!=b['q'])))


def audit(log):
    (_,row,journal,folder),=[r for r in registry(375) if r[0]==375]
    root,pins=trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    reviews=json.loads(signed(root/'summary.json',pins['summary.json']))['scenarios']
    def read(name):
        return np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False)
    with read('signals.npz') as data:
        days=data['days'].astype('datetime64[D]')
        indices,dual=schedules(data['Usignal'],data['Wsignal'])
        for k,ix in indices.items():
            require(np.array_equal(ix,data[k+'origin']) and
                    np.array_equal(ix>0,data[k+'signal']),'merged schedule')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[0])=='2015-03-27'
            and str(days[-1])=='2021-12-30' and dual.shape==(len(days),17),'days')
    late=days>=np.datetime64('2019-01-01')
    for mode in SCENARIOS:
        delay=int(mode in ('joint','late'))
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        with read(mode+'.npz') as data:
            books={k:data[k] for k in KEYS}
        extra=reviews[mode]['extra']
        net,exposure={},{}
        for k,r in books.items():
            verify_row(r,indices[k],delay)
            cash,_,_=reconstruct(r,bp,days)
            reported=reviews[mode]['arms'][k]
            require(int(cash.sum())==round(reported['net']*100),'cash')
            net[k]=halves(cash,late)
            exposure[k]=reported['exposure_pct']
        overlap=overlaps(books['W'],books['U'],late)
        require(np.array_equal(overlap/[1,100],np.asarray(extra['W']['hours'])[:,:,:2]),'overlap')
        choice=rivalry(books['A'],books['B'],dual,late)
        for k,field in [('A','deferred'),('B','morning')]:
            require(np.array_equal(choice[field],np.asarray(extra[k]['effects'])[:,1,0]),'priority count')
        delta={}
        for k in 'AU':
            delta[k]=[b-a for b,a in zip(net['B'],net[k])]
            require(delta[k]==[round(z*100) for z in extra['B'][k]['money']],'settled difference')
        require(sum(choice['direct']+choice['other'])==sum(delta['A']),'decomposition')
        equal=normalized(net['B'],net['U'],exposure['B'],exposure['U'])
        log('MATCH',mode=mode,choice=choice,overlap=overlap.tolist(),net=net,
            delta=delta,exposure=exposure,equal=equal,index_debit=extra['B']['U']['scaled'])
    log('PASS',books=len(KEYS)*len(SCENARIOS))


def run(name):
    require(re.fullmatch('merge375_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S2 r375 simultaneous rights, cash and reported exposure',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_merge375.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])
