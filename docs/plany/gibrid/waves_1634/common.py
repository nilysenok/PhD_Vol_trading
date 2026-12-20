"""One fixed allocation over all necessary DEV quarters? Certify its feasibility limit."""
from pathlib import Path
import os,sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from .bank import HERE,N,read,ref,io,score,source
from . import issue,screen,hull,scale,verify_hull


def get(key):
    x=issue.DATA[key]
    y=issue.DB[key]['y']
    a=x['J']
    w,lim,bench,valid,prices=screen.reference(issue.DB[key])
    Z=[np.zeros_like(a)]
    for cards,train,locks in hull.TRAIN:
        for n,g,j,f in cards:
            b,z,s=issue.get_modules(g)[0].design(x,22,j,f)
            pred=b*np.exp(z*np.asarray(train[key][str(n)]['coef'])[4+17*s+np.arange(17)])
            assert io.values_hash(pred)==locks[key]['forecasts'][str(n)]
            Z.append(np.log(pred/a))
    limits=np.r_[bench,np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]]
    return np.stack(Z),y,a,limits


def bound(pack,m):
    Z,y,a,limits=pack
    valid=y>0
    shift=np.einsum('i,ijk->jk',m,Z)
    raw=a*np.exp(Z)
    avg=np.einsum('i,ijk->jk',m,raw)
    _,metrics=score.metrics(y,a*np.exp(shift))
    true=np.array([metrics[k] for k in ('loss','rmse','mae')])
    losses=scale.supporting(Z,raw,y,a,shift,avg)
    r=y[valid]/a[valid]
    w=(valid/(17*valid.sum(0)))[valid]
    g=w*(1.-r*np.exp(-shift[valid]))
    row=true[0]-np.dot(g,shift[valid])+np.einsum('ij,j->i',Z[:,valid],g)
    assert abs(verify_hull.lower(Z[:,valid],r,w,shift[valid])-row.min())<1e-11
    return np.vstack([row,losses])/limits[:,None]-1.,true/limits-1.


def test(packs,keys):
    n=351
    m=np.eye(1,n)[0]
    planes=[]
    names=[]
    for step in range(32):
        score_now=[]
        for key in keys:
            a,b=bound(packs[key],m)
            planes.extend(a)
            names.extend(key+'_'+metric for metric in ('q','r','m'))
            score_now.extend(b)
        if max(score_now)<-1e-9:
            return dict(status=1,margin=max(score_now),conditions='',steps=step)
        L=len(planes)
        prog=linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[planes,-np.ones(L)],b_ub=np.zeros(L),
                     A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)],
                     method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert prog.success
        weights=np.maximum(-prog.ineqlin.marginals,0.)
        weights/=weights.sum()
        margin=np.dot(weights,np.asarray(planes)).min()
        if margin>1e-8:
            active=sorted({names[i] for i in np.flatnonzero(weights>0.)})
            return dict(status=-1,margin=margin,conditions=' '.join(active),steps=step+1)
        m=np.maximum(prog.x[:-1],0.)
        m/=m.sum()
    return dict(status=0,margin=0.,conditions='',steps=32)


def run(write):
    for name in ('COMMON.md','scale.csv','scale.py','common.py'):
        ref.frozen(HERE/name)
    hull.init(os.environ['GIBRID_CACHE'])
    q=pd.read_csv(HERE/'scale.csv')
    keys=q.loc[(q.status==1)&q.block.str.startswith('T2019'),'block'].tolist()
    assert len(keys)==9 and len(q)==16 and (q.status!=0).all()
    packs={key:get(key) for key in keys}
    items=[]
    for i in range(len(keys)):
        for j in range(i+1,len(keys)):
            items.append(dict(left=keys[i],right=keys[j],**test(packs,[keys[i],keys[j]])))
    items.append(dict(left='ALL9',right='ALL9',**test(packs,keys)))
    out=pd.DataFrame(items)
    print(out.status.value_counts().to_dict(),items[-1],flush=True)
    screen.save(HERE/'common.csv',out,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
