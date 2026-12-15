"""K716. Standardization on a personal probability measure."""
import numpy as np
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES
from . import queue711

PARTS='CUTDLJ'
CHANNELS=dict(S='SC',V='VU',A='AD')
MODELS=[k+t for k in CHANNELS for t in PARTS]
PAIRS=[(r,p) for k,r in CHANNELS.items() for p in ('XP',k+'T')]


def controls(s):
    return list(PARENTS)+[k for k in MODELS if k[0]==s and k!=CHANNELS[s]]


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    for row in reciprocal(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})):
        row['signal']=keys[row['signal']]
        yield row


def cell(x,z,r):
    if (not len(r) or (r<0).any() or not (r>0).any() or not np.isfinite(r).all()
        or not np.isin(x,[0,1]).all() or not np.isin(z,[0,1]).all()):
        raise ValueError('personal support')
    n=len(r)
    gamma=n/(n+22)
    m=r.mean()
    q=z.mean()
    def conditional(s,mask):
        return s[mask].mean() if mask.any() else s.mean()
    c0,c1=(conditional(np.minimum(r,4.),z==j) for j in [0,1])
    u0,u1=(conditional(np.maximum(0.,r-4.),z==j) for j in [0,1])
    np.testing.assert_allclose((1.-q)*(c0+u0)+q*(c1+u1),m,atol=1.e-11,rtol=1.e-11)
    table=np.ones((3,6))
    rows=[]
    for j in (0,1):
        inside=x==j
        nx=inside.sum()
        w=nx/(nx+22)
        qx=conditional(z,inside)
        mx=conditional(r,inside)
        a=w*gamma*(qx-q)*(c1-c0)/m
        b=w*gamma*(qx-q)*(u1-u0)/m
        d=w*gamma*(mx-m)/m
        residual=r[inside]-np.where(z[inside],c1+u1,c0+u0)
        check=w*gamma*residual.mean()/m if nx else 0.
        np.testing.assert_allclose(d-a-b,check,rtol=1.e-11,atol=1.e-11)
        table[j]=[1+a,1+b,1+a+b,1+d,m*(1+a+b),m*(1+d)]
        rows.append(dict(state=j,n=n,nx=nx,m=m,q=q,qx=qx,gamma=gamma,weight=w,
                         c0=c0,c1=c1,u0=u0,u1=u1,mx=mx,a=a,b=b,d=d,remainder=d-a-b))
    if not (np.isfinite(table)&(table>0.)).all():
        raise ValueError('transport')
    return table,rows


def fit(key,names,v,x,z,y,xp,current,release):
    channel=key['channel']
    if not np.all(np.isfinite(xp)&(xp>0)):
        raise ValueError('archive')
    info=[row for row in queue711.support(key,names,v,x,z,current) if row['mode']=='bounds']
    samples=[]
    for i,rec in enumerate(info):
        del rec['mode']
        use=~np.isnat(v[:,i])&(x[:,i,1]<2)&(z[:,i,1]<2)
        r=y[use,i]/xp[use,i]
        if not (np.isfinite(r)&(r>=0)).all():
            raise ValueError('target')
        a=x[use,i,1]
        b=z[use,i,1]
        samples.append((a,b,r))
        matrix=np.bincount(2*a+b,minlength=4)
        dates=v[use,i]
        rec.update(dates=len(np.unique(dates)),n0=(a==0).sum(),n1=(a==1).sum(),
                   k0=(b==0).sum(),k1=(b==1).sum(),positive=int((r>0).any()),
                   excess=(r>4.).sum(),excess_dates=len(np.unique(dates[r>4.])),
                   **dict(zip(('c00','c01','c10','c11'),matrix)))
        rec['active']*=rec['positive']
    warm=all(min(row['origins'],row['pooled'])>=22 and
             min(row[t] for t in ['x0','x1','z0','z1'])>=2 and row['positive'] for row in info)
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
