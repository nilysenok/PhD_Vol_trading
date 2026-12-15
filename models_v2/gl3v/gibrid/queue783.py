"""K786. Revision and private stress under a disjoint-endpoint gradient."""
from fractions import Fraction as F
import numpy as np
from .queue759 import UNIT as U,BROKEN
from .queue773 import effects

KEYS='UVWK'
LABELS=('F0',)+tuple(k+'_'+a for k in KEYS for a in 'FDPN')


def delta(a,b):
    x,y=F(float(a)),F(float(b))
    if min(x,y)<=0:
        raise ValueError('bad level')
    return (x-y)/(x+y)


def exclude(z):
    s=sum(z)
    return [(s-v)/(len(z)-1) for v in z]


def signals(dates,names,rv,base,xp,idx):
    out=np.zeros((len(idx),len(names),5),dtype='<i8')
    for j,s in enumerate(idx):
        if not s:
            continue
        d=s-1
        if not np.all(rv[d]>0) or ('IRAO' in names and dates[d]==BROKEN):
            continue
        p=list(map(delta,rv[d],base[d]))
        q=list(map(delta,xp[s],xp[d]))
        u=[(x-y)/2 for x,y in zip(p,exclude(p))]
        v=[(x-y)/2 for x,y in zip(q,exclude(q))]
        w=exclude([x*y for x,y in zip(p,q)])
        k=exclude([x*x for x in p])
        for i,b in enumerate(v):
            out[j,i]=[1]+[round(U*z) for z in (u[i],b,b*w[i],b*k[i])]
    return out


def graph(d,t):
    n=len(d)
    if len(set(d))!=n or len(set(t))!=n or not (d<t).all():
        raise ValueError('timing')
    start={x:j for j,x in enumerate(d)}
    edges=[(i,start[x]) for i,x in enumerate(t) if x in start]
    left,right=zip(*edges) if edges else ((),())
    degree=np.full(n,n-1)
    for i,j in edges:
        degree[i]-=1
        degree[j]-=1
    return np.array(left,int),np.array(right,int),int(degree.min()) if n else 0


def prepare(old,cut):
    if old:
        d,t,x,r=map(np.concatenate,zip(*old))
    else:
        d=t=np.array([],dtype='datetime64[D]')
        x=np.empty((0,17,4),int)
        r=np.empty((0,17),int)
    if not (t<cut).all() or x.shape[1:]!=(17,4) or r.shape!=x.shape[:2]:
        raise ValueError('immature or invalid')
    a,b,lo=graph(d,t)
    n=len(t)
    k=n*(n-1)//2
    var=int(np.any(x!=x[:1],axis=(0,1)).sum()) if n else 0
    info=dict(n=n,k=k,c=len(a),apart=k-len(a),minimum=lo,variation=var)
    return info,(x,r,a,b),n>=22 and lo>0 and var==4


def pair_terms(x,y,a,b):
    x=x.astype(object)
    y=y.astype(object)
    total=len(x)*(x*y).sum(0)-x.sum(0)*y.sum(0)
    return total-((x[a]-x[b])*(y[a]-y[b])).sum(0)


def fit(x,y,a,b,m,kind):
    n=len(x)
    if kind=='D':
        a=b=np.array([],int)
        weight=F(1,n)
    else:
        weight=F(n,n*(n-1)-2*len(a))
    g=np.array([float(weight*t/(U*U)) for t in pair_terms(x,y,a,b)])/m
    v=np.array([float(weight*t/(U*U)) for t in pair_terms(x,x,a,b)])
    if (v<0).any():
        raise ValueError('curvature')
    mu=x.astype(object).sum(0).astype(float)/(n*U)
    theta=np.clip(-g.mean()/(22+v.mean()),-.25,.25)
    return g,v,mu,theta


def apply(names,state,z,xp):
    info,(raw,y,a,b),active=state
    m=(22+y.astype(object).sum(0).astype(float)/U)/(22+len(y)) if active else np.ones(17)
    preds={'F0':xp*m}
    stakes={}
    params=[]
    for j,k in enumerate(KEYS):
        for kind in 'FDP':
            x=raw[...,j]
            use=z[...,j+1]
            if kind=='P':
                x=np.roll(x,1,axis=1)
                use=np.roll(use,1,axis=1)
            if active:
                g,v,mu,slope=fit(x,y,a,b,m,kind)
            else:
                g=v=mu=np.zeros(17)
                slope=0.
            for i,name in enumerate(names):
                params.append(dict(signal=k,kind=kind,ticker=name,G=g[i],V=v[i],mu=mu[i],
                                   m=m[i],theta=slope))
            stake=slope*np.where(z[...,0]==1,use/U-mu,0.)
            assert np.max(np.abs(stake))<=.5
            preds[k+'_'+kind]=preds['F0']/(1+stake)
            if kind=='F':
                stakes[k]=stake
        preds[k+'_N']=xp/(1+stakes[k])
    assert tuple(preds)==LABELS
    return preds,stakes,params
