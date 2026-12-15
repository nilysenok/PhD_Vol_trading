"""K759. Matured local curvature diagnostics for a fixed expiry time."""
from decimal import Decimal as D
from hashlib import sha256
import numpy as np
from .queue742 import daily,BROKEN

SIGNALS='RDB'
LAGS=(18,23,28)
EPS=D('1e-12')


def digest(a):
    return sha256(a.astype('<i8').tobytes()).hexdigest()


def current(raw,axis):
    a=np.full((len(axis),len(raw),3),-1,dtype='<i8')
    for i,(days,y,bad) in enumerate(raw):
        indices=np.searchsorted(days,axis)
        for t in np.flatnonzero((indices>=22)&(indices<len(days))):
            j=indices[t]
            if days[j]!=axis[t] or (bad and BROKEN in days[j-22:j+1]):
                continue
            total=sum(map(int,y[j-22:j]))
            if total>0:
                a[t,i,:2]=total,y[j]
    known=a[:,:,0]>0
    a[:,:,2]=np.where(known,known.sum(1,keepdims=True)-1,-1)
    return a


def settle(raw,axis,now):
    result=np.zeros((*now.shape[:2],4),dtype='<i8')
    status=np.where(now[:,:,0]<0,0,np.where(now[:,:,2]<8,1,2))
    for i,(days,y,bad) in enumerate(raw):
        assert len(days)==0 or days[-1]<=axis[-1]
        for t in np.flatnonzero(status[:,i]==2):
            q=days.searchsorted(axis[t])
            assert days[q]==axis[t]
            if q+29>=len(days):
                continue
            if bad and BROKEN in days[q+1:q+30]:
                status[t,i]=3
                continue
            status[t,i]=4
            result[t,i]=[11*(2*int(y[q+j])-int(y[q+j-1])-int(y[q+j+1])) for j in LAGS]+[1]
    return result,status


def support(a,b,status):
    valid=b[:,:,3]==1
    assert np.array_equal(valid,status==4)
    cnt=valid.sum(0)
    meta=dict(known=digest(a),settled=digest(b),
              **dict(zip(('history','narrow','young','broken','n'),np.bincount(status.ravel(),minlength=5))),
              dates=valid.any(1).sum(),names=(cnt>0).sum(),personal=cnt.min())
    high=(22*a[:,:,1]>a[:,:,0])&(a[:,:,0]>0)
    low=(22*a[:,:,1]<a[:,:,0])&(a[:,:,0]>0)
    for name,x in zip(SIGNALS,[high,low,high.sum(1,keepdims=True)>high]):
        active=(valid&x).any(1).sum()
        yield dict(signal=name,**meta,active=active,ready=int(active>=22 and cnt.min()>0))


def signals(row):
    z={i:1-(D(22)/(21+D(22*int(y))/int(f))).sqrt()
       for i,(f,y,n) in enumerate(row) if f>0}
    p={i:max(x,D(0)) for i,x in z.items()}
    total=sum(p.values(),D(0))
    return {i:(p[i],max(-x,D(0)),(total-p[i])/int(row[i,2])) for i,x in z.items() if row[i,2]>=8}


def calculate(a,b):
    for t,(sample,future) in enumerate(zip(a,b)):
        x=signals(sample)
        k={i:[D(int(y))/int(sample[i,0]) for y in row[:3]]
           for i,row in enumerate(future) if row[3]}
        if not k:
            continue
        mu=[sum(col)/len(k) for col in zip(*k.values())]
        for i,v in k.items():
            yield t,i,x[i],v,[y-m for y,m in zip(v,mu)]


def summary(rows,j,col):
    bydate={}
    for row in rows:
        t=row[0]
        x=row[2][j]
        bydate.setdefault(t,[]).append([x]+[x*y for y in row[col]])
    n=len(bydate)
    if not n:
        return dict(n=0,dates=0,positive=0,stable=0)
    means=[[sum(z)/len(a) for z in zip(*a)] for a in bydate.values()]
    x,left,middle,right=[sum(z)/n for z in zip(*means)]
    def three(l,m,r):
        return m,m-l,m-r
    totals=three(left,middle,right)
    minima=[v-max(z)/n for v,z in zip(totals,zip(*(three(*r[1:]) for r in means)))]
    vals=[x,left,middle,right,*totals[1:],*minima]
    keys='x a18 a23 a28 d18 d28 m23 m18 m28'.split()
    return dict(n=len(rows),dates=n,positive=int(min(totals)>EPS),stable=int(min(totals+tuple(minima))>EPS),
                **{k:float(v) if abs(v)>D('1e-35') else 0. for k,v in zip(keys,vals)})


def moments(a,b,axis,names,outer):
    rows=list(calculate(a,b))
    cases=[('all','raw',rows,3),('all','relative',rows,4)]
    if outer:
        cases.extend(('ticker',name,[u for u in rows if u[1]==i],3) for i,name in enumerate(names))
        months=axis.astype('datetime64[M]')
        for m in months[0].astype('datetime64[Y]').astype('datetime64[M]')+np.arange(12):
            cases.append(('month',str(m),[u for u in rows if months[u[0]]==m],3))
    for j,key in enumerate(SIGNALS):
        for kind,name,subset,col in cases:
            yield dict(signal=key,axis=kind,key=name,**summary(subset,j,col))
