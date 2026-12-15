"""K722. Standardization on a personal probability measure."""
import numpy as np
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES
from . import queue718

PARTS='CFTDLJ'
CHANNELS=dict(S='ST',V='VT',A='AT')
MODELS=[k+t for k in CHANNELS for t in PARTS]
PAIRS=[(r,p) for k,r in CHANNELS.items() for p in ('XP',k+'C')]


def controls(s):
    return list(PARENTS)+[k for k in MODELS if k[0]==s and k!=CHANNELS[s]]


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    for row in reciprocal(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})):
        row['signal']=keys[row['signal']]
        yield row


def cell(x,z,r):
    n=len(r)
    if (not n or (r<0).any() or not (r>0).any() or not np.isfinite(r).all()
        or not np.isin(x,[0,1]).all() or z.shape!=(n,5)
        or not (z>=0).all() or not (z.sum(1)==1.).all()):
        raise ValueError('sample')
    gamma=n/(n+22)
    m=r.mean()
    mass=z.sum(0)
    pi=mass/n
    total=(z*r[:,None]).sum(0)
    mu=np.divide(total,mass,out=np.full(5,m),where=mass>0)
    den=mass[1]+mass[2]
    pooled=(total[1]+total[2])/den if den else m
    coarse=mu.copy()
    coarse[1:3]=pooled
    np.testing.assert_allclose([pi@mu,pi@coarse],m,atol=1.e-11,rtol=1.e-11)
    k=min(mass[1:3])
    eta=k/(1+k)
    table=np.ones((3,6))
    rows=[]
    for j in (0,1):
        inside=x==j
        nx=inside.sum()
        w=nx/(nx+22)
        L=gamma*w
        px=z[inside].mean(0) if nx else pi
        mx=r[inside].mean() if nx else m
        c,f,d=1+L*(np.array([px@coarse,px@mu,mx])-m)/m
        t=c+eta*(f-c)
        diff=(L*(px[2]*pi[1]-px[1]*pi[2])*(mu[2]-mu[1])/(m*(pi[1]+pi[2]))
              if den else 0.)
        remainder=L*(r[inside]-(z[inside]*mu).sum(1)).mean()/m if nx else 0.
        np.testing.assert_allclose([f-c,d-f],[diff,remainder],atol=1.e-11,rtol=1.e-11)
        table[j]=[c,f,t,d,m*t,m*d]
        row=dict(state=j,n=n,nx=nx,m=m,mx=mx,gamma=gamma,weight=w,K=k,eta=eta,
                 mu12=pooled,C=c,F=f,T=t,D=d,delta=f-c,remainder=d-f)
        for label,values in [('pi',pi),('px',px),('mu',mu)]:
            row.update({label+str(i):u for i,u in enumerate(values)})
        rows.append(row)
    if not (np.isfinite(table)&(table>0.)).all():
        raise ValueError('forecast')
    return table,rows


def fit(key,names,v,x,z,y,xp,current,release):
    if not np.all(np.isfinite(xp)&(xp>0)):
        raise ValueError('archive')
    info=list(queue718.support(key,names,v,x,z,current))
    samples=[]
    for i,rec in enumerate(info):
        ok=(~np.isnat(v[:,i]))&(x[:,i]<2)&(z[:,i,4]<16)
        r=y[ok,i]/xp[ok,i]
        if not (np.isfinite(r)&(r>=0)).all() or len(r)!=rec['pairs']:
            raise ValueError('target')
        a=x[ok,i]
        b=z[ok,i]/16
        samples.append((a,b,r))
        rec.update(positive=(r>0).sum(),n0=(a==0).sum(),n1=(a==1).sum(),
                   **{'dates'+str(j):len(np.unique(v[ok,i][b[:,j]>0])) for j in range(5)})
        rec['active']*=int(rec['positive']>0)
    warm=all(min(row['origins'],row['pooled'])>=22 and
             min(row[t] for t in ['x0','x1','c0','c1','c2','c3'])>=2 and row['positive'] for row in info)
    if warm and not all(row['active'] for row in info):
        raise ValueError('unusable block')
    params=[]
    table=None
    if release:
        table=np.ones((17,3,6))
        if warm:
            for i,sample in enumerate(samples):
                table[i],rows=cell(*sample)
                params.extend(dict(**key,ticker=names[i],**row) for row in rows)
    return info,params,table


def predict(table,x,xp):
    return xp[...,None]*table[np.arange(17),x]
