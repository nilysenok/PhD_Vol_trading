"""K779. Orthogonal share means under a common direct slope."""
from collections import defaultdict
from math import fsum
import numpy as np
from .queue759 import UNIT as U,even
from .queue773 import effects
from . import queue746 as prev,queue775 as diag

KEYS='ABCI'
HEADS=('D','F','Q','P','N0')
LABELS=('M','IM')+tuple(k+'_'+a for k in KEYS for a in HEADS)
L=12252240
K=22.


def ratio(y,xp):
    a,b=float(y).as_integer_ratio()
    c,d=float(xp).as_integer_ratio()
    value=even(U*a*d,b*c)
    if value<=0:
        raise ValueError('training R')
    return value


def sample(s,y,v,z,xp,parts,mask):
    d,i=np.where(mask)
    return (s[d],v[mask],i,z[mask][:,[0,52,53,54]],
            np.array([ratio(u,b) for u,b in zip(y[mask],xp[mask])],dtype='i8'),parts[mask])


def prepare(old,start):
    info=prev.support(old,start)
    join=tuple(map(np.concatenate,zip(*old))) if old else None
    data=tuple(t[join[3][:,0]==1] for t in join) if join else None
    info['ready']=len(data[0]) if data else 0
    info['dates']=len(np.unique(data[0])) if data else 0
    ok=info['dates']>=22 and len(np.unique(data[2]))==17
    for k in 'abc':
        _,general,personal=diag.signs(data,k)
        ok&=general and (k!='b' or personal)
    info['active']=int(ok)
    return info,data


def overlaps(mass):
    # Doubled coordinates support an exact half-turn for odd integer length.
    total=sum(mass)
    if not total:
        return
    j=0
    edge=2*mass[0]-total
    for i,m in enumerate(mass):
        left=2*m
        while left:
            while edge<=0:
                j=(j+1)%len(mass)
                edge+=2*mass[j]
            n=min(edge,left)
            yield i,j,n
            left-=n
            edge-=n


def rotate(groups,units,raw):
    q=raw/U
    qp=q.copy()
    selfmass=np.zeros(len(q))
    den=2*L*U*U
    for group in groups:
        use=[i for i in group if raw[i,2:6].sum()>0]
        if not use:
            continue
        vectors=raw[use,2:6].tolist()
        totals=list(map(sum,vectors))
        mass=[units[i]*t for i,t in zip(use,totals)]
        row=[0]*len(use)
        col=[0]*len(use)
        qp[use,2:6]=0.
        for i,j,n in overlaps(mass):
            row[i]+=n
            col[j]+=n
            if i==j:
                selfmass[use[i]]+=n/den
            for b,value in enumerate(vectors[j],2):
                qp[use[i],b]+=n*value/(totals[j]*2*units[use[i]]*U)
        assert row==col==[2*m for m in mass]
        weights=np.array([units[t]/(L*U) for t in use])
        np.testing.assert_allclose(weights@qp[use],weights@q[use],rtol=1.e-12,atol=1.e-13)
    np.testing.assert_allclose(qp.sum(1),1.,rtol=1.e-13)
    return qp,selfmass


def archive(data):
    s,v,i,z,ru,raw=data
    _,back,count=np.unique(s,return_inverse=True,return_counts=True)
    num=count[back]
    assert (num<=17).all()
    units=[a*(L//b) for a,b in zip(ru.tolist(),num.tolist())]
    assert all(L%t==0 for t in range(1,18))
    groups=defaultdict(list)
    for t,(name,period) in enumerate(zip(i,s.astype('datetime64[M]').astype(int)//3)):
        groups[name,period].append(t)
    qp,selfmass=rotate(groups.values(),units,raw)
    return 1./num,ru/U,raw/U,qp,selfmass


def transform(d):
    return d/(U//4+abs(d))


def fit(w,R,q,qp,selfmass,z):
    n=fsum(w)
    wr=w*R
    S=fsum(wr)
    sc=np.array([fsum(wr*a) for a in q.T])
    mu=(S+K)/(n+K)
    pi=(sc+K/7)/(S+K)
    center=fsum(w*z)/n
    x=z-center
    t=fsum(wr*x)/(8*(S+K))
    def slopes(parts):
        h=np.array([fsum(wr*x*a) for a in parts.T])/(8*(sc+K/7))
        V=fsum(pi*(h-t)**2)
        assert abs(pi@h-t)<1.e-13 and abs(h).max()<=.25+1.e-13
        assert V<=min(1./64,.0625-t*t)+1.e-13
        return h,V
    h,V=slopes(q)
    _,Vp=slopes(qp)
    _,Vn=slopes(np.broadcast_to(sc/S,q.shape))
    same,V0=slopes(np.broadcast_to(pi,q.shape))
    assert np.max(abs(same-t))<1.e-13 and V0<1.e-24
    u=x*x/(1+t*x)**2
    den=fsum(w*u*u)
    slope=fsum(w*u*(R/(mu*(1+t*x)**2)-1))/den if den else 0.
    a=min(max(slope,0.),.0625-t*t)
    stats=dict(mu=mu,center=center,t=t,V=V,a=a,Vp=Vp,Vn=Vn,
               mass=fsum(sc[2:6]),selfmass=fsum(selfmass))
    return stats,pi,h


def predict(z,model):
    p,pi,h=model
    x=z-p['center']
    assert np.max(np.abs(x),initial=0.)<=2.
    f=p['mu']*(1+p['t']*x)**2
    issued=np.array([f]+[f+p['mu']*p[k]*x*x for k in ('V','a','Vp','Vn')])
    check=p['mu']*np.sum(pi*(1+x[...,None]*h)**2,axis=-1)
    np.testing.assert_allclose(check,issued[1],rtol=1.e-13,atol=1.e-13)
    return issued


def apply(names,state,z,xp):
    info,data=state
    active=info['active']
    ready=z[:,:,0]==1
    result={k:np.ones_like(xp) for k in LABELS}
    params=[]
    if info['ready']:
        values=archive(data)
    for k in KEYS:
        col='ABCB'.index('B' if k=='I' else k)
        for j,ticker in (enumerate(names) if k=='I' else [(None,'ALL')]):
            mask=slice(None) if j is None else data[2]==j if data else []
            n=len(data[0][mask]) if data else 0
            N=fsum(values[0][mask]) if n else 0.
            p=dict(mu=1.,center=0.,t=0.,V=0.,a=0.,Vp=0.,Vn=0.,mass=0.,selfmass=0.)
            if active:
                model=fit(*(a[mask] for a in values),transform(data[3][mask,col+1]))
                p=model[0]
                idx=ready if j is None else (ready[:,j],j)
                z1=transform(z[:,:,52+col][idx])
                preds=predict(z1,model)
                if j is None:
                    result['M'][idx]=p['mu']
                    for label,vector in zip(HEADS,preds):
                        result[k+'_'+label][idx]=vector
                else:
                    alpha=N/(N+K)
                    result['IM'][idx]=alpha*p['mu']+(1-alpha)*result['M'][idx]
                    for label,vector in zip(HEADS,preds):
                        result['I_'+label][idx]=alpha*vector+(1-alpha)*result['B_'+label][idx]
            params.append(dict(signal=k,ticker=ticker,n=n,weight=N,**p))
    forecasts={key:xp*m for key,m in result.items()}
    for value in forecasts.values():
        assert (np.isfinite(value)&(value>0.)).all()
    stakes={k:forecasts[k+'_D']/forecasts[k+'_F']-1 for k in KEYS}
    return forecasts,stakes,params
