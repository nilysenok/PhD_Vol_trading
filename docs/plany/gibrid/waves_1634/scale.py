"""Simultaneous necessary conditions for all three quarter metrics under a common log pool."""
from pathlib import Path
import os,sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from .bank import HERE,N,read,ref,io,score,source
from . import issue,screen,hull,verify_scale,verify_hull


def supporting(Z,raw,y,a,shift,avg):
    valid=y>0
    v=valid.sum(0)
    fact=np.where(valid,y,0.)
    f=a*np.exp(shift)
    assert np.all(f<=avg+1e-12)
    residual=np.where(valid,(f-fact).clip(min=0)+(avg-fact).clip(max=0),0.)
    norm=np.sqrt((residual**2).sum(0)/v)
    sgn=np.sign(residual)
    b=residual/np.where(norm==0,1,norm)
    rows=[]
    for d in (b,sgn):
        w=d/(17*v)
        g=w.clip(min=0)*f
        t=np.einsum('ti,mti->m',g,Z)+np.sum(g*(1.-shift)-w*fact)
        rows.append(t+np.einsum('ti,mti->m',w.clip(max=0),raw))
    other=verify_scale.cuts(Z,y,a,shift,avg)
    rows=np.asarray(rows)
    assert other.shape==rows.shape and abs(rows-other).max()<1e-13
    return np.minimum(rows,other)


def search(Z,y,a,limits):
    valid=y>0
    r=y[valid]/a[valid]
    w=(valid/(17*valid.sum(0)))[valid]
    raw=a*np.exp(Z)
    n=len(Z)
    planes=[]
    best=np.inf
    strength=-np.inf
    q=Z[:,valid]
    m=np.zeros(n)
    m[0]=1.
    for i in range(40):
        shift=np.einsum('i,ijk->jk',m,Z)
        avg=np.einsum('i,ijk->jk',m,raw)
        forecast=a*np.exp(shift)
        _,result=score.metrics(y,forecast)
        true=np.asarray([result[k] for k in ('loss','rmse','mae')])
        best=min(best,float(max(true/limits-1.)))
        if np.all(true+1e-12<limits):
            return 1,0.,best,i
        cuts=supporting(Z,raw,y,a,shift,avg)
        g=w*(1.-r*np.exp(-shift[valid]))
        row=true[0]-np.dot(g,shift[valid])+np.einsum('ij,j->i',q,g)
        dual=verify_hull.lower(q,r,w,shift[valid])
        assert abs(dual-row.min())<1e-11
        planes.extend(np.vstack((row,cuts))/limits[:,None]-1.)
        L=len(planes)
        program=linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[planes,-np.ones(L)],b_ub=np.zeros(L),
             A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)],
             method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert program.success
        t=np.maximum(-program.ineqlin.marginals,0.)
        t/=t.sum()
        strength=max(strength,np.dot(t,np.asarray(planes)).min())
        if strength>1e-8:
            return -1,strength,best,i+1
        m=np.maximum(program.x[:-1],0.)
        m/=m.sum()
    return 0,strength,best,40


def run(write):
    for name in ('SCALE.md','verify_scale.py','scale.py','joint.csv','hull.csv','hull.py','HULL.md'):
        ref.frozen(HERE/name)
    hull.init(os.environ['GIBRID_CACHE'])
    rows=[]
    for key,x in issue.DATA.items():
        if 'Q' not in key or not key.endswith('_22'):
            continue
        a=x['J']
        y=issue.DB[key]['y']
        w,lim,bench,valid,prices=screen.reference(issue.DB[key])
        Z=[np.zeros_like(a)]
        for cards,train,locks in hull.TRAIN:
            for n,g,j,f in cards:
                b,z,s=issue.get_modules(g)[0].design(x,22,j,f)
                pred=b*np.exp(z*np.asarray(train[key][str(n)]['coef'])[4+17*s+np.arange(17)])
                assert io.values_hash(pred)==locks[key]['forecasts'][str(n)]
                Z.append(np.log(pred/a))
        rmse,mae=np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]
        status,margin,upper,steps=search(np.stack(Z),y,a,np.array([bench,rmse,mae]))
        rows.append(dict(block=key,status=status,margin=margin,upper=upper,steps=steps))
        print(key,status,margin,steps,flush=True)
    screen.save(HERE/'scale.csv',pd.DataFrame(rows),write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
