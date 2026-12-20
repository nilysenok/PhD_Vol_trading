"""Prespecified extra Monte Carlo resolution, without changing primary decisions."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
from audit_reversal import registry, trace, signed, require, HERE, DATA

OUT=HERE/'science/S2'
BATCH=20000
VERIFY={'98A','98B','98C'}
PRIOR='b3df11b76179154392c49c275d2d9375273f64f776f7fcaf66f9d855eacac8aa'


def adjust(nums,denom):
    order=np.argsort(nums,kind='stable')
    factors=np.arange(len(nums),0,-1,dtype='i8')
    require(denom*len(nums)*20 < 2**63,'overflow')
    adjusted=np.empty_like(factors)
    adjusted[order]=np.minimum(denom,np.maximum.accumulate(nums[order]*factors))
    return adjusted


def tape(half,starts,block):
    n=len(half)
    require(n>=block and np.max(np.abs(half.astype(float)))*n*4 < 2**62,'integer range')
    s=np.concatenate(([0],np.cumsum(np.concatenate((half,half[:block])))))
    chunks=s[block:block+n]-s[:n]
    tail=n-(starts.shape[1]-1)*block
    short=s[tail:tail+n]-s[:n]
    sums=chunks[starts[:,:-1]].sum(axis=1)+short[starts[:,-1]]
    return int(np.count_nonzero(sums>=2*half.sum()))


def draws(series,split,eligible,force,steps,block=21,batch=BATCH,seed=5801,prune=True):
    """Integer Holm lower bounds suffice to discard rows, never to accept one."""
    rng=np.random.Generator(np.random.PCG64(seed))
    m,n=series.shape
    denom=batch*steps+1
    counts=np.zeros((m,2),dtype=np.int64)
    examined=np.zeros(m,dtype=np.int64)
    live=np.ones(m,dtype=bool)
    for step in range(steps):
        if not live.any():
            break
        for col,part in enumerate((series[:,:split],series[:,split:])):
            length=part.shape[1]
            starts=rng.integers(length,size=(batch,(length+block-1)//block))
            for ix in np.flatnonzero(live):
                counts[ix,col]+=tape(part[ix],starts,block)
        examined[live]+=batch
        if not step:
            initial=counts.copy()
        lower=np.where(eligible,counts.max(axis=1)+1,denom)
        adjusted=adjust(lower,denom)
        if prune:
            live=eligible & ((adjusted*20<denom)|force)
    require(np.all(examined[adjusted*20<denom]==denom-1),'truncated success')
    return initial,counts,examined,adjusted


def daily(b,n):
    x=np.zeros(n,dtype='i8')
    np.add.at(x,b['day'],b['net'])
    if 'next_net' in b.dtype.names:
        carry=b[b['sell']>=54]
        d=carry['day'].astype(int)
        np.subtract.at(x,d,carry['next_net'])
        if 'future_net' in b.dtype.names:
            marks=carry['future_net']
            require(np.array_equal(marks.sum(axis=1),carry['next_net']),'future')
            for k in range(marks.shape[1]):
                use=marks[:,k]!=0
                np.add.at(x,d[use]+1+k,marks[use,k])
        else:
            np.add.at(x,d+1,carry['next_net'])
    require(x.sum()==b['net'].sum(),'cash')
    return x


def inputs(last):
    prior=[json.loads(r) for r in signed(OUT/'feasible383_01.jsonl',PRIOR).splitlines()]
    require(prior[-1]['event']=='PASS','baseline')
    pins={r['number']:r['pins'] for r in prior if r['event']=='ROUND'}
    keys=[]
    series=[]
    old=[]
    eligible=[]
    split=None
    register=[]
    for n,row,journal,folder in registry(last):
        root,files=trace(row,journal,folder)
        if n<=383:
            require(all(files[k]==v for k,v in pins[n].items()),'source change')
        marked={k:files[k] for k in ('summary.json','base.npz','signals.npz')}
        register.append(marked)
        def read(k):
            return signed(root/k,marked[k])
        result=json.loads(read('summary.json'))
        base=result['scenarios']['base']
        require(result['number']==n and [a for a,_,_ in result['pairs']]==list('ABC'),'pairs')
        with np.load(BytesIO(read('signals.npz')),allow_pickle=False) as data:
            days=data['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[0])=='2015-03-27'
                and str(days[-1])=='2021-12-30','period')
        if split is None:
            split=int(sum(days<np.datetime64('2019-01-01')))
            dates=days
        require(np.array_equal(dates,days),'calendar')
        if n==72:
            rec,=[e for e in journal if e['id']=='r72a' and e['state']=='COMPLETE']
            orig=json.loads(signed(DATA/'r72a/summary.json',rec['output']['summary.json']))
            require(orig['decision']=='INSUFFICIENT' and
                    all(not orig['scenarios']['base']['tests'][k]['powered'] for k in 'ABC'),'old 72')
        with np.load(BytesIO(read('base.npz')),allow_pickle=False) as data:
            names={key for a,b,_ in result['pairs'] for key in (a,b)}
            money={key:daily(data[key],len(days)) for key in names}
        for a,b,off in result['pairs']:
            rule=base['tests'][a]
            shift=float(off)*100000
            require(abs(shift-round(shift))<1e-8,'cash offset')
            series.append(money[a]-money[b]+round(shift))
            keys.append(str(n)+a)
            eligible.append(bool(rule['powered']))
            old.append(rule['blocks']['21']['p'])
    for k in 'ABC':
        keys.append('72v1'+k)
        series.append(np.zeros(len(days),dtype='i8'))
        eligible.append(False)
        old.append(1.)
    require(len(keys)==len(set(keys))==3*(last-57)+3,'family')
    return (keys,np.array(series),np.array(eligible),np.array(old),split,
            sha256(json.dumps(register,sort_keys=True).encode()).hexdigest())


def independent(x,split,steps,block=21):
    # Rebuild individual block totals using modular indexing, no prefix sums.
    rng=np.random.default_rng(5801)
    indexes=[]
    for z in np.split(x,[split]):
        n=len(z)
        width=(n+block-1)//block
        values=z[(np.arange(n)[:,None]+np.arange(block))%n]
        indexes.append((values.sum(axis=1),values[:,:(n-1)%block+1].sum(axis=1),width,2*z.sum()))
    counts=[0,0]
    for _ in range(steps):
        for j,(full,short,width,threshold) in enumerate(indexes):
            ix=rng.integers(0,len(full),size=(BATCH,width))
            sums=short[ix[:,-1]]
            for v in ix[:,:-1].T:
                sums+=full[v]
            counts[j]+=int((sums>=threshold).sum())
    return counts


def audit(last,emit):
    keys,x,eligible,old,split,source=inputs(last)
    force=np.array([k in VERIFY for k in keys])
    m=len(keys)
    steps=(m+9)//10
    size=BATCH*steps
    emit('PINS',members=m,source=source,steps=steps,draws=size,split=split)
    initial,totals,used,adj=draws(x,split,eligible,force,steps)
    baseline=(initial.max(axis=1)+1)/(1+BATCH)
    errors=np.flatnonzero(baseline!=old)
    require(not len(errors),('prior p',[(keys[i],baseline[i],old[i]) for i in errors[:5]]))
    coarse=adjust(np.where(eligible,initial.max(axis=1)+1,BATCH+1),BATCH+1)
    for i in np.flatnonzero(force):
        require(independent(x[i],split,steps)==totals[i].tolist(),'independent '+keys[i])
    for ix in range(0,m,10):
        part={}
        for i in range(ix,min(ix+10,m)):
            kind='MISSING' if not eligible[i] else 'FULL' if used[i]==size else 'BOUND'
            part[keys[i]]=dict(kind=kind,old=initial[i].tolist(),coarse=int(coarse[i]),
                               used=int(used[i]),tail=totals[i].tolist(),holm_lower=int(adj[i]))
        emit('RESULT',values=part)
    emit('PASS',count=m,full=int(sum(used==size)),evaluated=int(used.sum()),
         budget=m*size,rejections=[keys[i] for i in np.flatnonzero(20*adj<size+1)],
         prior=[keys[i] for i in np.flatnonzero(20*coarse<BATCH+1)],calls=0)


def run(last,target):
    require(last in (383,417) and re.fullmatch('precision'+str(last)+'_[0-9]{2}[.]jsonl',target),'scope')
    with (OUT/target).open('x') as out:
        def emit(event,**values):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values),
                             sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',last=last,calls=0,prior=PRIOR,
             code={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),
                       HERE/'audit_reversal.py',OUT/'PRECISION.md')})
        try:
            audit(last,emit)
        except BaseException as e:
            emit('ERROR',detail=str(e)[:320])
            raise


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
