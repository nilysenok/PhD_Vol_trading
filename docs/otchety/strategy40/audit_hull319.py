"""Certificates of failure for a convex combination. No portfolio weights are fitted."""
from datetime import datetime, timezone
from fractions import Fraction
from math import ceil, fsum
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
from scipy.optimize import linprog

from audit_blocks319 import HERE, inputs, need, HASH, draws

CURRENT='fd551fe5826d39b669daa4717edf44a4d5f7a5170047f8243302389a9e48bc2d'
HISTORY='e8a2a81dd793963195ba53a872d16dc33da36c5023a51a1f2498df4146b424dd'
SCALE = 10**9
GAP = 5
WEIGHT = 10**8
GROUPS = 20


def months(rows, half, starts):
    # Each month of the numerator may be omitted at a negligible cash difference.
    # Upward slack for the 1e-12 cell tolerance on up to 31 days in pp.
    x=rows['coverage'][half]['series']
    size=starts.shape[1]*3
    need(len(x)==size and abs(fsum(x)-rows['trading_delta_pp']['main'][half])<1e-10,'path')
    u=[ceil(Fraction(a)*SCALE)+GAP for a in x]
    need(all(abs(v)<10**14 for v in u),'bound')
    a=np.asarray(u,dtype=np.int64)
    return (a+np.roll(a,-1)+np.roll(a,-2))[starts].sum(axis=1)


def collect(load,emit):
    earlier=list(map(json.loads,load('development_29.jsonl',HISTORY).splitlines()))
    latest=list(map(json.loads,load('blocks319_01.jsonl',CURRENT).splitlines()))
    for receipt in (earlier,latest):
        need(receipt[0]['event']=='START' and receipt[-1]['event']=='PASS','status')
    files=[(row['id'],row['pin']) for batch in earlier if batch.get('strategy')=='S3'
           for row in batch['rows']]
    need([k for k,_ in files]==[str(n)+v for n in range(70,310) for v in 'ABC'],'prior order')
    pins={int(k[:-1]):v for k,v in files}
    need(all(v==pins[int(k[:-1])] for k,v in files),'prior pins')
    for row in latest:
        if row['event']=='PIN' and row['file'].startswith('S3/series07/out'):
            k=int(Path(row['file']).stem[3:])
            need(k not in pins,'repeat')
            pins[k]=row['sha']
    need(list(pins)==list(range(70,320)),'scope')
    starts=draws()
    m=np.empty((2,10000,750),dtype=np.int64)
    names=[]
    for n,pin in pins.items():
        s=1+(n-70)//40
        folder='S3/' if s==1 else f'S3/series{s:02}/'
        raw=load(folder+f'out{n}.json',pin)
        candidates=json.loads(raw)['candidates']
        need(set(candidates)==set('ABC'),'members')
        for letter in 'ABC':
            ctl=candidates[letter]['controls']['K0']
            for side,h in enumerate(('h1','h2')):
                m[side,:,len(names)]=months(ctl,h,starts[side])
            names.append(str(n)+letter)
    need(len(names)==750,'width')
    emit('PANEL',count=len(names),order=HASH(','.join(names).encode()),
         digest=HASH(m.astype('<i8',copy=False).tobytes()))
    return m


def exact(a,indices,weights):
    need(len(indices)==len(weights)>0 and all(0<=i<len(a) for i in indices),'indices')
    need(all(isinstance(w,int) and w>0 for w in weights),'positive weights')
    # Python integers avoid overflow. No numerical solver tolerance enters acceptance.
    return max(sum(int(a[i,j])*w for i,w in zip(indices,weights)) for j in range(a.shape[1]))


def separate(a):
    need(a.ndim==2 and a.dtype.kind=='i' and min(a.shape)>0,'input')
    whole=np.max(a,axis=1)
    if np.min(whole)<0:
        i=int(np.argmin(whole))
        return [i],[1],int(whole[i])
    if (np.min(a,axis=0)>=0).any():
        return None
    b=a.astype(float)/SCALE
    n=len(b)
    # Rows are repeat draws and parts. The columns are already fixed strategies.
    # Seek a distribution over draw rows, never over strategies.
    x=linprog(np.r_[np.zeros(n),1.],A_ub=np.column_stack([b.T,-np.ones(b.shape[1])]),
              b_ub=np.zeros(b.shape[1]),A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1.],
              bounds=[(0,None)]*n+[(None,None)],method='highs')
    if not x.success or x.fun>=0:
        return None
    w=[round(float(t)*WEIGHT) for t in x.x[:-1]]
    ii=[i for i,t in enumerate(w) if t>0]
    ww=[w[i] for i in ii]
    val=exact(a,ii,ww)
    if val<0:
        return ii,ww,val


def certificates(m,groups,emit):
    need(m.shape[0]==2 and m.shape[1]%groups==0,'split')
    shared=(m.max(axis=2)<0).any(axis=0)
    emit('DIRECT',bad=int(shared.sum()))
    occupied=set()
    failures=0
    for g in range(groups):
        # For each draw count at most one failure, even when both halves are negative.
        items=np.arange(g,m.shape[1],groups)
        a=m[:,items,:].reshape(-1,m.shape[2])
        result=separate(a)
        if result is None:
            emit('INCONCLUSIVE',group=g)
            continue
        ii,ww,val=result
        rows=[[int(items[i%len(items)])+1,i//len(items)+1,w] for i,w in zip(ii,ww)]
        used={d for d,_,_ in rows}
        need(not occupied.intersection(used),'overlap')
        occupied.update(used)
        failures+=1
        emit('CERTIFICATE',group=g,terms=rows,total=sum(ww),maximum=val)
    return failures


def run(ref, trial):
    need(re.fullmatch('[a-f0-9]{40}',ref) and re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'hull319_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                   **fields),allow_nan=False,sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        pins={p:HASH((HERE/p).read_bytes()) for p in (Path(__file__).name,'audit_blocks319.py',
                              'audit_information.py','audit_resampling.py','audit_trend.py')}
        emit('START',ref=ref,code=pins,calls=0,groups=GROUPS,scale=SCALE,slack=GAP)
        try:
            m=collect(inputs(ref,emit),emit)
            count=certificates(m,GROUPS,emit)
            emit('PASS',calls=0,proven=count,excluded=count>=5)
        except BaseException as exc:
            emit('STOP',calls=0,reason=str(exc)[:240])
            raise


if __name__=='__main__':
    run(*sys.argv[1:])
