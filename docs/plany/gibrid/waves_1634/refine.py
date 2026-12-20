"""Look for valid loss witnesses in the four undecided geometric pooling cases."""
import os,sys
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from . import order,hull,common,screen
from .bank import HERE,ref,score
from ..series_844_883 import verify


def loss(data,m,confirm=False):
    Z,y,a,limits=data
    p=a*np.exp(np.einsum('i,ijk->jk',m,Z))
    mask=y>0
    e=np.where(mask,p-y,0.)
    w=mask/(17*mask.sum(0))
    rmse=np.sqrt(np.sum(e*e,axis=0)/mask.sum(0))
    s=np.stack([e/p,p*e/np.maximum(rmse,1e-20),p*np.sign(e)])
    grad=np.einsum('ijk,njk->in',s*w,Z)
    _,values=score.metrics(y,p)
    v=np.asarray([values[k] for k in ('loss','rmse','mae')])
    if confirm:
        other=verify.metrics(p[None],y)[0]
        np.testing.assert_allclose(other,v,atol=1e-13,rtol=1e-12)
        assert np.min(m)>=0 and abs(m.sum()-1.)<1e-13
    return v/limits-1.,grad/limits[:,None]


def seek(packs):
    # Column generation suggests a small working set, no impossibility claims.
    full=np.eye(1,351)[0]
    active=[0]
    best=np.inf
    for step in range(12):
        def calc(m,verify=False):
            return [np.concatenate(t) for t in zip(*(loss(p,m,verify) for p in packs))]
        vals,grad=calc(full,True)
        best=min(best,float(max(vals)))
        if best< -1e-7:
            break
        for g in grad:
            for column in np.argsort(g,kind='stable'):
                if column not in active:
                    active.append(int(column))
                    break
        @lru_cache(maxsize=1)
        def local(key):
            m=np.zeros(351)
            m[active]=np.frombuffer(key,dtype=float)
            v,g=calc(m)
            return v,g[:,active]
        def con(x):
            return x[-1]-local(x[:-1].tobytes())[0]
        def jac(x):
            g=local(x[:-1].tobytes())[1]
            return np.c_[-g,np.ones(len(g))]
        out=minimize(lambda x:x[-1],np.r_[full[active],max(vals)],method='SLSQP',
                jac=lambda x:np.r_[np.zeros(len(active)),1.],bounds=[(0.,1.)]*len(active)+[(-1.,None)],
                constraints=[dict(type='eq',fun=lambda x:x[:-1].sum()-1.,
                                jac=lambda x:np.r_[np.ones(len(active)),0.]),
                             dict(type='ineq',fun=con,jac=jac)],options={'ftol':1e-11,'maxiter':45})
        full[active]=out.x[:-1].clip(0,1)
        full/=full.sum()
    best=min(best,float(max(calc(full,True)[0])))
    return dict(status=int(best< -1e-7),upper=best,steps=step+1)


def run(write):
    for name in ('REFINE.md','refine.py','order.csv','common.csv','regime_groups.csv'):
        ref.frozen(HERE/name)
    hull.init(os.environ['GIBRID_CACHE'])
    keys,groups=order.feasibility()
    packs={k:common.get(k) for k in keys}
    items=[]
    for group in [k for k in groups if groups[k]==0]:
        item=seek([packs[k] for k in group])
        print(group,item,flush=True)
        items.append(dict(quarters=' '.join(group),**item))
        groups[group]=item['status']
    screen.save(HERE/'refined.csv',pd.DataFrame(items),write)
    db=order.restore(order.Path(os.environ['GIBRID_CACHE']))
    series={k:order.columns(db[k],False) for k in keys}
    prior=pd.read_csv(HERE/'order.csv',float_precision='round_trip')
    results=[]
    for old in prior.itertuples():
        vals={k:series[k][old.source,old.score] for k in keys}
        upper=order.need(vals,groups,1)
        assert old.lower<=upper<=old.upper
        results.append(dict(source=old.source,score=old.score,lower=old.lower,upper=upper))
    screen.save(HERE/'refined_order.csv',pd.DataFrame(results),write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
