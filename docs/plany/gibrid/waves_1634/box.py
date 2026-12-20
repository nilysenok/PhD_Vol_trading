"""Profile/level projection class. No model is issued by this diagnostic."""
import os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .bank import HERE,N,restore,source,score,ref
from . import projection,screen,verify_box
DATA=None


def check(design,r,w):
    # Independent of the constrained Newton routine, use a tangent at L-BFGS-B.
    u,v=design.T
    def objective(t):
        logshift=t[0]*u+t[1]*v
        current=r*np.exp(-logshift)
        cost=np.sum(w*(current-1-np.log(r)+logshift))
        slope=w*(1-current)
        return cost,np.array([(slope*u).sum(),(slope*v).sum()])
    sol=minimize(objective,[0.,0.],method='L-BFGS-B',jac=True,bounds=((-1.,1.),)*2,
                 options={'gtol':1e-14,'ftol':1e-15,'maxiter':80})
    value,g=objective(sol.x)
    a=value-np.dot(g,sol.x)-abs(g).sum()
    b,c=verify_box.bound(design,r,w)
    assert a<=c+1e-11 and b<=value+1e-11 and c-b<2e-9*w.sum()
    assert abs(c-value)<1e-11
    return min(a,b),max(value,c),abs(value-c)


def init(cache):
    global DATA
    DATA=restore(Path(cache))
    screen.DATA=DATA,score.controls(source.OLD)[0]
    with np.load(projection.filename('full')) as archive:
        axis=archive['dates'].astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970
        idx=np.where(axis==2016)[0]-1
        for path in ['x','y']:
            assert np.isnan(archive[path][2][:,idx]).all()


def one(key,f,j):
    x=DATA[key]
    tag,period,h0=key.split('_')
    h=int(h0)
    y=x['y']
    w,name,bench,valid,prices=screen.reference(x)
    rmse,mae=np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]
    sig=projection.lag(x['s'],False)[(1,5,22).index(h),f]
    other=projection.lag(x['s'],True)[(1,5,22).index(h),f]
    np.testing.assert_allclose(sig,other,rtol=0,atol=1e-10,equal_nan=True)
    ready=np.isfinite(sig)
    if 'Q' not in period:
        assert ready.sum(0).min()>=22
    avg=np.nansum(sig,axis=1,keepdims=True)/ready.sum(1,keepdims=True).clip(min=1)
    u=np.where(ready,avg,0.)
    design=np.stack([u,np.nan_to_num(sig)-u],axis=-1)
    base=x['V'][j]
    cold=period=='2015Q1'
    if cold:
        base=x['J'] if h==22 else x['K']
        design[:]=0.
    lo,hi,err=check(design[valid],y[valid]/base[valid],w[valid])
    size=abs(design).sum(-1)
    projection_y=np.clip(y,base*np.exp(-size),base*np.exp(size))
    _,cheap=score.metrics(y,projection_y)
    activity=int((((abs(np.log(base/x['V'][N.index('L_J')]))+size)>0).sum(0)>=22).sum())
    breadth=None
    if 'Q' not in period:
        breadth=0
        for i in range(17):
            t=valid[:,i]
            l,_,e=check(design[t,i],y[t,i]/base[t,i],w[t,i])
            breadth+=int(l<=name[i]+1e-10/17)
            err=max(err,e)
    limits=lo-bench,cheap['mae']-mae,cheap['rmse']-rmse
    ok=int(limits[0]<=1e-10 and max(limits[1:])<=1e-13 and activity>=9)
    return dict(id=25*f+j,source=N[j],family=f,branch=tag,block=period,h=h,
        bound=limits[0],upper=hi-bench,error=err,mae=limits[1],rmse=limits[2],
        possible=ok,breadth=breadth if breadth is not None else -1,active=activity,share=float(w[size>0].sum()))


def job(pair):
    return [one(key,*pair) for key in DATA]


def run(write):
    for name in ('box.py','verify_box.py','PROJECTION.md','projection.py','verify_project.py',
                 'h22/project.py','h22/CRITIQUE.md','PROJECT.json','BOX.md','screen.py'):
        ref.frozen(HERE/name)
    with ProcessPoolExecutor(5,initializer=init,initargs=(os.environ['GIBRID_CACHE'],)) as pool:
        results=pool.map(job,[(f,j) for f in (0,1) for j in range(25)])
        t=pd.DataFrame([r for part in results for r in part])
    assert len(t)==2700 and t.error.max()<1e-11
    tab=screen.aggregate(t)
    screen.save(HERE/'box_bounds.csv',t,write)
    screen.save(HERE/'box_ceiling.csv',tab,write)
    print('BOX',t.error.max(),(t.upper-t.bound).max())
    p=tab.groupby(['family','id','h']).can.min().unstack()
    print(p.assign(joint=p.min(axis=1)).groupby(level=0).sum())


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
