"""Loss partitions of previously locked forecasts. No new forecasts or admission."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from . import third
from .runner import HERE, ref, require, io
from .audit import audit


def loss(r):
    return r-1-np.log(r)


def savings(a,y):
    mask=y>0
    w=mask/(mask.sum(0)*17)
    r=np.where(mask,y/a,1.)
    def capacity(axis):
        mass=w.sum(axis=axis)
        mean=np.divide((w*r).sum(axis=axis),mass,out=np.ones_like(mass,dtype=float),where=mass>0)
        return np.sum(mass*loss(mean))
    return np.array([capacity(None),capacity(0),capacity(1)])


def residual(b,y):
    # Alternative indexing by valid entries and the minimized conditional deviance.
    j,i=np.nonzero(y>0)
    weights=1/(17*np.bincount(i)[i])
    x=y[j,i]/b[j,i]
    out=[]
    for group in (i*0,i,j):
        sums=np.bincount(group,weights=weights*x)
        mass=np.bincount(group,weights=weights)
        ratio=x*mass[group]/sums[group]
        out.append(np.sum(weights*(ratio-1-np.log(ratio))))
    return np.array(out)


def synthetic():
    a=np.ones((80,17))
    y=np.ones_like(a)*2
    y[0]=0
    y[3,4]=np.nan
    np.testing.assert_allclose(savings(a,y),loss(2),atol=1e-14)
    np.testing.assert_allclose(residual(a,y),0.,atol=1e-14)
    for k in [np.arange(1,18)[None],np.arange(1,81)[:,None]]:
        y=a*k
        q=savings(a,y)
        np.testing.assert_allclose(q+residual(a,y),np.mean(loss(y)),atol=1e-12)
        assert q.max()>q.min()+1e-5


def main():
    for name in ['BOUND.md','bound.py']:
        ref.frozen(HERE/name)
    audit(3)
    synthetic()
    packets,locks,details,_=third.release()
    root=HERE/'results3'
    for k,v in [('LOCK',locks),('TRAIN',details)]:
        assert json.loads((root/(k+'.json')).read_text())==v
    l=pd.read_csv(root/'ledger.csv',float_precision='round_trip')
    rows=[]
    for row in l[l['round']>=1274].itertuples():
        key=f'{row.branch}_{row.block}_{row.h}'
        _,y,_,a,b=packets[key]
        i=row.round-1234
        assert io.values_hash(a[i])==locks[key]['forecasts'][str(row.round)]
        assert io.values_hash(y)==locks[key]['labels']
        cap=savings(a[i],y)
        check=residual(b[i],y)
        assert abs(cap+check-row.loss).max()<1e-11
        require(cap[0]>=-1e-12 and cap[0]<=min(cap[1:])+1e-12,'NESTED')
        for label,num,rest in zip(('block','name','morning'),cap,check):
            gap=row.gap-num
            assert abs(gap+1e-12)>1e-11
            rows.append(dict(round=row.round,branch=row.branch,block=row.block,h=row.h,partition=label,
                             gap=row.gap,saving=num,limit_gap=gap,possible=int(gap < -1e-12),
                             error=abs(rest+num-row.loss)))
    df=pd.DataFrame(rows)
    assert len(df)==1620
    p=HERE/'bounds.csv'
    if sys.argv[1:]==['--write']:
        with p.open('x') as out:
            out.write(df.to_csv(index=False))
    assert p.read_text()==df.to_csv(index=False)
    print('PASS 540 decompositions × 3, max error',df.error.max())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    main()
