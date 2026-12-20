"""Necessary conditions before any issue, never returns fitted oracle actions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys
import json
import numpy as np
import pandas as pd
from .bank import restore,HERE,source,score,N,ref
from . import first,second,independent,mathq

DATA=None


def verify(m,r,z,w,n,radius):
    low,high=mathq.certificate(m,r,z,w,n,radius)
    l,u=independent.bounds(m,r,z,w,-radius,radius,n)
    error=max(abs(low-l).max(),abs(high-u).max())
    assert error<1e-11 and (low<=high+1e-12).all()
    return np.minimum(low,l),np.maximum(high,u),error


def reference(x):
    y=x['y']
    valid=y>0
    count=valid.sum(0)
    wt=valid/(17*count)
    m=np.where(valid,y,1.)/x['V']
    q=np.sum(wt[None]*(m-1.-np.log(m)),axis=1)
    names=q.min(0)
    bench=q.sum(1).min()
    lim=DATA[1]
    return wt,names,bench,valid,lim


def one(key,job):
    x=DATA[0][key]
    path,block,h0=key.split('_')
    h=int(h0)
    y=x['y']
    wmin,name,bench,valid,prices=reference(x)
    rmse,mae=np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]
    assert abs(bench-min(prices[key][m][0] for m in N))<1e-11
    i,j,f=job
    base,z,s=DATA[2].design(x,h,j,f)
    b,z2,state=DATA[3].design(x,h,j,f)
    assert np.max(abs(b/base-1))<1e-10 and np.max(abs(z-z2))<1e-10 and np.array_equal(s,state)
    cold=block=='2015Q1'
    if cold:
        z=np.zeros_like(z)
    ratio=y[valid]/base[valid]
    v=z[valid]
    w=wmin[valid]
    idx=(17*s+np.arange(17))[valid]
    lo,hi,error=verify(idx,ratio,v,w,51,1.)
    breadth=int((lo.reshape(3,17).sum(0)<=name+1e-10/17).sum())
    if DATA[2].shared(h,f):
        lo,hi,err=verify(s[valid],ratio,v,w,3,1.)
        error=max(error,err)
    # Separate pointwise lower bounds on both scale losses and an upper bound on activity.
    left=base*np.exp(-abs(z))
    right=base*np.exp(abs(z))
    projection=np.clip(y,left,right)
    _,scale=score.metrics(y,projection)
    possible=abs(np.log(base/x['V'][N.index('L_J')]))+abs(z)>0
    activity=int(((possible.sum(0))>=22).sum())
    limits=(lo.sum()-bench,scale['mae']-mae,scale['rmse']-rmse)
    ok=int(limits[0]<=1e-10 and max(limits[1:])<=1e-13 and activity>=9)
    return dict(id=i,source=N[j],family=f,branch=path,block=block,h=h,
                bound=limits[0],upper=hi.sum()-bench,error=error,mae=limits[1],rmse=limits[2],
                possible=ok,breadth=breadth,active=activity,groups=len(np.unique(idx)),share=float(w[abs(v)>1e-12].sum()))


def init(cache,wave):
    global DATA
    if wave==1:
        a,b=first,second
    else:
        import importlib
        a,b=[importlib.import_module('.'+k+str(wave),__package__) for k in ('wave','verify')]
    DATA=restore(Path(cache)),score.controls(source.OLD)[0],a,b


def work(job):
    return [one(key,job) for key in DATA[0]]


def save(path,data,write):
    raw=data.to_csv(index=False)
    if write:
        with path.open('x') as out:
            out.write(raw)
    assert path.read_text()==raw


def aggregate(df):
    keys=['id','source','family','branch','h']
    q=df.block.str.contains('Q')
    tab=df[q].groupby(keys).agg(max_wins=('possible','sum'),max_q=('bound',lambda x:int((x<=1e-10).sum())))
    g=df[~q].set_index(keys)
    tab=tab.join(g[['possible','breadth','bound','mae','rmse']])
    tab['can']=((tab.max_wins>=np.where(tab.index.get_level_values('branch')=='full',3,9))&
                (tab.possible==1)&(tab.breadth>=9)).astype(int)
    return tab.reset_index()


def run(n,write):
    for name in ['bank.py','mathq.py','independent.py','screen.py','SEAL.json','GATES.md',f'BOUND{n}.md']:
        ref.frozen(HERE/name)
    for name in (['first.py','second.py'] if n==1 else [f'wave{n}.py',f'verify{n}.py']):
        ref.frozen(HERE/name)
    jobs=[(25*f+j,j,f) for f in range(5) for j in range(25)]
    with ProcessPoolExecutor(5,initializer=init,initargs=(os.environ['GIBRID_CACHE'],n)) as pool:
        out=[r for part in pool.map(work,jobs) for r in part]
    df=pd.DataFrame(out)
    assert len(df)==6750 and df.error.max()<1e-11
    tab=aggregate(df)
    save(HERE/f'bounds{n}.csv',df,write)
    save(HERE/f'ceiling{n}.csv',tab,write)
    by=tab.groupby(['family','id','h']).can.min().unstack()
    print('MAX ERROR',df.error.max(),(df.upper-df.bound).max())
    print(by.assign(all_h=by.min(axis=1)).groupby(level=0).sum())
    print('both branches and all h',int(by.min(axis=1).sum()))


if __name__=='__main__':
    if not __debug__ or sys.argv[2:] not in ([],['--write']):
        raise SystemExit('wave [--write]')
    run(int(sys.argv[1]),sys.argv[2:]==['--write'])
