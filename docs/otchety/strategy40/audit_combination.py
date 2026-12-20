"""Upper bound from common drawdown intervals on already verified development cash flows."""
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import linprog

from audit_reversal import HERE, ledger, registry, trace, signed, require

OUT=HERE/'science/S2'
YEARS=Fraction(9884,1461)
TARGET=YEARS*Fraction(11,12)
FIRST='b3df11b76179154392c49c275d2d9375273f64f776f7fcaf66f9d855eacac8aa'


def windows(curve):
    """One running peak and following low per ticker. No artificial zero before day 1."""
    fall=np.maximum.accumulate(curve,axis=0)-curve
    return tuple((int(np.argmax(curve[:t+1,j])),int(t)) for j,t in enumerate(fall.argmax(axis=0)))


def decline(cumulative,pairs):
    require(len(pairs)==cumulative.shape[2],'window count')
    result=np.zeros(len(cumulative),dtype=np.int64)
    for j,(a,b) in enumerate(pairs):
        require(type(a)==type(b)==int and 0<=a<=b<cumulative.shape[1],'invalid endpoints')
        result+=cumulative[:,a,j]-cumulative[:,b,j]
    return result


def exact(curves,certificate):
    require(curves.dtype==np.dtype('int64') and curves.ndim==3,'cash type')
    safe=(2**62-1)//(2*curves.shape[2])
    require(curves.max()<=safe and curves.min()>=-safe,'range')
    money=curves[:,-1].sum(axis=1).tolist()
    denom=0
    sums=[0]*len(curves)
    for weight,pairs in certificate:
        require(type(weight)==int and weight>0,'integer weight')
        denom+=weight
        values=decline(curves,pairs).tolist()
        sums=[x+weight*y for x,y in zip(sums,values)]
    require(denom>0,'empty witness')
    slack=[TARGET.numerator*x-TARGET.denominator*denom*y for x,y in zip(sums,money)]
    if min(slack)<0:
        return None
    if not any(y>0 for y in money):
        return None
    q=max(Fraction(y*denom,x) for x,y in zip(sums,money) if y>0)
    if q>=TARGET:
        return None
    require(all(y*denom*q.denominator<=q.numerator*x for x,y in zip(sums,money)),'proof')
    # One digest per set of integer inequalities, independent of printing precision.
    return dict(numerator=q.numerator,denominator=q.denominator,ratio=float(q/YEARS),
                annual_cap=float(q/YEARS*Fraction(24,5)),rows=len(sums),mass=denom,
                witness=sha256(json.dumps([money,sums]).encode()).hexdigest())


def separate(curves,max_iter=256):
    require(curves.ndim==3 and curves.dtype==np.dtype('int64'),'cash arrays')
    require(np.max(curves)<2**50 and np.min(curves)>-2**50 and curves.shape[2]<=17,'bound')
    keys=[((0,0),)*curves.shape[2]]
    total=curves[:,-1].sum(1)
    scale=np.maximum(1,np.maximum(np.abs(total),np.max(np.abs(curves),axis=(1,2))))
    losses=[]
    for step in range(1,max_iter+1):
        loss=decline(curves,keys[-1])
        losses.append((total-float(TARGET)*loss)/scale)
        # min t subject to sum_z p_z (profit - b*loss_z)/scale <= t for every book
        mat=np.column_stack([*losses,-np.ones(len(curves))])
        lp=linprog([0]*step+[1],A_ub=mat,b_ub=np.zeros(len(curves)),A_eq=[[1]*step+[0]],b_eq=[1],
                   bounds=[(0,None)]*step+[(None,None)],method='highs')
        require(lp.success,lp.message)
        if lp.fun<1e-8:
            weights=[round(float(p)*10**12) for p in lp.x[:-1]]
            proof=[(w,k) for k,w in zip(keys,weights) if w>0]
            checked=exact(curves,proof)
            if checked:
                return dict(status='CERTIFIED',steps=step,intervals=proof,**checked)
        prices=-lp.ineqlin.marginals/scale
        mix=np.zeros(curves.shape[1:],dtype=float)
        for i in np.flatnonzero(prices>0):
            mix+=prices[i]*curves[i]
        key=windows(mix)
        if key in keys:
            break
        keys.append(key)
    return dict(status='INCONCLUSIVE',steps=step)


def family(last,prior,emit):
    log=OUT/('feasible383_01.jsonl' if last==377 else 'feasible417_01.jsonl')
    require(last!=377 or prior==FIRST,'prior')
    proof=list(map(json.loads,signed(log,prior).splitlines()))
    require(proof[0]['event']=='START' and proof[-1]['event']=='PASS' and proof[-1]['calls']==0,
            'incomplete measurements')
    source={r['number']:r for r in proof if r['event']=='ROUND'}
    n=3*(last-57)
    require(set(source)==set(range(58,(383 if last==377 else last)+1)),'scope')
    curves=np.empty((n,1709,17),dtype=np.int64)
    count=0
    for i,rec,journal,folder in registry(last):
        root,pins=trace(rec,journal,folder)
        saved=source[i]
        key=pins['base.npz']
        require(key==saved['pins']['base.npz'],'version')
        emit('INPUT',number=i,sha=key)
        with np.load(BytesIO(signed(root/'base.npz',key)),allow_pickle=False) as archive:
            require(len(saved['arms'])==3,'arms')
            for label,row in zip('ABC',saved['arms']):
                net,_=ledger(archive[label],1709)
                require(row['id']==str(i)+label and row['cash']==sha256(net.astype('<i8').tobytes()).hexdigest()
                        and row['net']==int(net.sum()),'prior money')
                require(net.min()>-2**48 and net.max()<2**48,'cumsum range')
                np.cumsum(net,axis=0,out=curves[count])
                count+=1
    require(count==n,'missing member')
    return curves


def run(last,pin,target):
    require(last in (377,417) and re.fullmatch('[a-f0-9]{64}',pin)
            and re.fullmatch('combination'+str(last)+'_[0-9]{2}[.]jsonl',target),'scope')
    with (OUT/target).open('x') as out:
        def emit(event,**values):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,**values),
                             sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        code={f.name:sha256(f.read_bytes()).hexdigest() for f in
              (Path(__file__),HERE/'audit_reversal.py',OUT/'COMBINATION.md')}
        emit('START',prior=pin,last=last,code=code)
        try:
            curves=family(last,pin,emit)
            result=separate(curves)
            emit('FINISH',**result)
            print({k:v for k,v in result.items() if k!='intervals'})
        except BaseException as e:
            emit('ERROR',detail=str(e)[:320])
            raise


if __name__=='__main__':
    run(int(sys.argv[1]),*sys.argv[2:])
