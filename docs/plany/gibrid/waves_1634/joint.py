"""Find incompatibility certificates for each possible set of nine winning stocks."""
from itertools import combinations
from pathlib import Path
import sys,os
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from . import issue,screen,hull,verify_joint
from .bank import HERE,N,read,ref,io,score,source


def cuts(Z,r,w,limit,x):
    val=r*np.exp(-x)
    g=w*(1.-val)
    c=w*(val-1.-np.log(np.where(w>0,r,1.))+x)
    excess=c.sum(0)-limit
    a=np.einsum('mti,ti->im',Z,g)+(excess-(g*x).sum(0))[:,None]
    return a,excess


def certify(Z,r,w,lim,bench,key):
    assert np.allclose(w.sum(0),1.) and np.all(w[r<=0]==0)
    # A positive weighted sum of cuts on every vertex rejects a complete set.
    library=[]
    err=0.
    def add(x):
        nonlocal err
        a,loss=cuts(Z,r,w,lim,x)
        b=verify_joint.cuts(Z,r,w,lim,x)
        err=max(err,float(np.max(abs(a-b))))
        assert err<1e-11
        safe=np.minimum(a,b)
        joint=safe.mean(0)+lim.mean()-bench
        library.append(np.vstack([safe,joint]))
        return np.r_[loss,loss.mean()+lim.mean()-bench]
    add(np.zeros_like(r))
    add(Z.mean(0))
    sets=np.array(list(combinations(range(17),9)),dtype=int)
    flags=np.zeros((len(sets),17),dtype=bool)
    flags[np.arange(len(sets))[:,None],sets]=True
    left=np.ones(len(sets),dtype=bool)
    conflicts=[]
    strengths=[]
    solved=0
    for _ in range(512):
        if not left.any():
            break
        need=np.r_[sets[np.argmax(left)],17]
        # A minimax LP gives a separating hyperplane or a new point for refinement.
        L=len(library)
        rows=np.array(library)[:,need,:].reshape(-1,len(Z))
        problem=linprog(np.r_[np.zeros(len(Z)),1.],A_ub=np.c_[rows,-np.ones(len(rows))],
                    b_ub=np.zeros(len(rows)),A_eq=np.r_[np.ones(len(Z)),0.][None,:],b_eq=[1.],
                    bounds=[(0,None)]*len(Z)+[(None,None)],method='highs',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert problem.success
        weights=np.maximum(-problem.ineqlin.marginals,0.)
        weights/=weights.sum()
        # Verify the dual directly on every original vertex, independently of status.
        strength=np.einsum('i,ij->j',weights,rows).min()
        if strength>1e-9:
            active=need[(weights.reshape(L,10)>0).any(0)]
            subset=active[active<17].tolist()
            conflicts.append(subset)
            strengths.append(float(strength))
            left&=~flags[:,subset].all(1)
            continue
        alpha=np.maximum(problem.x[:-1],0.)
        alpha/=alpha.sum()
        loss=add(np.einsum('m,mti->ti',alpha,Z))
        if max(loss[need]) < -1e-10:
            solved=1
            break
        if len(library)>32:
            break
    assert verify_joint.count9([set(v) for v in conflicts])==int(left.sum())
    print(key,len(conflicts),int(left.sum()),solved,flush=True)
    return dict(block=key,cuts=len(library),error=err,conflicts=len(conflicts),
         min_margin=min(strengths,default=0.),not_excluded=int(left.sum()),witness=solved,
         excluded=int(not left.any()),sets=' '.join(','.join(str(i) for i in v) or '*' for v in conflicts))


def run(write):
    for name in ('JOINT.md','verify_joint.py','joint.py','hull.csv','hull.py','HULL.md'):
        ref.frozen(HERE/name)
    hull.init(os.environ['GIBRID_CACHE'])
    rows=[]
    for key,x in issue.DATA.items():
        if 'Q' in key:
            continue
        h=int(key.split('_')[-1])
        a=x['J'] if h==22 else x['K']
        y=issue.DB[key]['y']
        w,lim,bench,valid,_=screen.reference(issue.DB[key])
        Z=[np.zeros_like(a)]
        for cards,train,locks in hull.TRAIN:
            for n,g,j,f in cards:
                b,z,s=issue.get_modules(g)[0].design(x,h,j,f)
                pred=b*np.exp(z*np.asarray(train[key][str(n)]['coef'])[4+17*s+np.arange(17)])
                assert io.values_hash(pred)==locks[key]['forecasts'][str(n)]
                Z.append(np.log(pred/a))
        rows.append(certify(np.stack(Z),np.where(valid,y,0.)/a,17*w,17*lim,bench,key))
    screen.save(HERE/'joint.csv',pd.DataFrame(rows),write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
