"""K746. Estimate timing at constant terminal event mass."""
from hashlib import sha256
import numpy as np
from . import queue742 as g

RULES=['U','FT','FJ','DT','DJ','WT','WJ']


def encode(raw):
    x=np.full((*raw.shape[:-1],3),np.nan)
    ok=raw[...,0]>0
    values=g.features(raw[ok])
    x[ok]=np.column_stack([-values['F'],values['D'],values['W']])
    return x


def history(archive,h,cut):
    past=archive[h]
    if not past:
        return (np.empty(0,dtype='datetime64[D]'),np.empty(0,dtype='datetime64[D]'),
                np.empty(0,dtype=int),np.empty((0,10),int),np.empty((0,h+1),int))
    s,v,i,raw,data=map(np.concatenate,zip(*past))
    if not ((s<v)&(v<cut)).all() or data.shape[1]!=h+1:
        raise ValueError('immature')
    return s,v,i,raw,data


def meta(s,v,i):
    return dict(days=len(np.unique(s)),n=len(s),names=len(np.unique(i)),last=str(v.max()) if len(s) else '')


def mask(rows,signal):
    s,v,i,raw,data=rows
    select=np.ones(len(s),bool) if signal!='W' else raw[:,5]>=2
    return tuple(a[select] for a in rows)


def training(rows,signal):
    s,v,i,_,_=mask(rows,signal)
    return meta(s,v,i)


def available(stats):
    return stats['days']>=22 and stats['names']==17


def events(raw,data,base):
    return (22*data>2*raw[:,int(base=='R'),None]).astype(float)


def center(rows,base):
    s,v,i,raw,data=rows
    mass=events(raw,data[:,-2:],base).mean(1)
    avg=mass.mean() if len(mass) else .5
    p=(np.bincount(i,weights=mass,minlength=17)+22*avg)/(np.bincount(i,minlength=17)+22)
    return p,meta(s,v,i)


def fit(rows,base,signal,mode):
    s,v,i,raw,data=mask(rows,signal)
    now=meta(s,v,i)
    if not available(now):
        return 0.,now
    x=encode(raw)[:,'FDW'.index(signal)]
    bits=events(raw,data,base)
    if mode=='T':
        assert bits.shape[1]==23
        z=(bits[:,-2:].mean(1)-bits.mean(1))/21
    else:
        z=(bits[:,-1]-bits[:,-2])/2
    _,ix,n=np.unique(s,return_inverse=True,return_counts=True)
    w=1./n[ix]
    theta=np.sum(w*x*z)/(22+np.sum(w*x*x))
    return theta,now


def distribute(p,u):
    a=np.minimum(p,1-p)
    d=np.clip(u,-a,a)
    pair=np.stack((p-d,p+d),axis=-1)
    if not (np.isfinite(pair)&(pair>=0)&(pair<=1)).all():
        raise ArithmeticError('mass')
    np.testing.assert_allclose(pair.sum(-1),np.broadcast_to(2*p,d.shape),rtol=0.,atol=1.e-15)
    return pair,d,int((abs(u)>a).sum())


def issue(past,slow,base,raw):
    p,stats=center(past,base)
    x=encode(raw)
    for rule in RULES:
        if rule=='U':
            theta=0.
            u=np.zeros(raw.shape[:2])
            info=stats
        else:
            signal,mode=rule
            theta,info=fit(slow if mode=='T' else past,base,signal,mode)
            a=x[:,:,'FDW'.index(signal)]
            u=np.where(np.isfinite(a),theta*a,0.)
        pair,d,clipped=distribute(p,u)
        yield rule,pair,d,dict(**info,theta=theta,requests=d.size,changed=(d!=0).sum(),clipped=clipped)


def measure(s,v,truth,pair,d):
    count=len(s)
    if not count:
        raise ValueError('empty group')
    days,ix,n=np.unique(s,return_inverse=True,return_counts=True)
    w=1./n[ix]/len(days)
    dt,iv=np.unique(v,return_inverse=True)
    p=pair.mean(1)
    realized=(pair-truth)**2
    ref=(p[:,None]-truth)**2
    tilt=2*d*(truth[:,1]-truth[:,0])
    cost=2*d*d
    def score(y):
        return np.sum(w*y)
    def flips(gain):
        total=score(gain)
        rem=total-np.bincount(iv,weights=w*gain)
        return int((np.sign(total)*rem < -1.e-12).sum()) if abs(total)>1.e-12 else 0
    gain=ref-realized
    np.testing.assert_allclose(gain.sum(1),tilt-cost,rtol=0,atol=1.e-14)
    return dict(valid=count,days_eval=len(days),end=score(realized[:,1]),both=score(realized.sum(1)),
                tilt=score(tilt),cost=score(cost),equal_cost=score(cost*(truth[:,0]==truth[:,1])),
                gain_end=score(gain[:,1]),gain_both=score(gain.sum(1)),flip_end=flips(gain[:,1]),
                flip_both=flips(gain.sum(1)))


def score(issued,base,mask,packet,names,outer,key,out,stream):
    s,v,i,raw,data=packet
    truth=events(raw,data[:,-2:],base)
    assert np.array_equal(i,np.nonzero(mask)[1])
    groups=[]
    if outer:
        groups=[('ticker',name,i==j) for j,name in enumerate(names)]
        months=s.astype('datetime64[M]')
        groups.extend(('month',str(m),months==m) for m in np.unique(months))
    for rule,pair,d,stats in issued:
        data=pair.astype('<f8').tobytes()
        stream.extend(data)
        k=dict(**key,base=base,rule=rule)
        p,delta=pair[mask],d[mask]
        result=measure(s,v,truth,p,delta)
        out['ledger'].append(dict(**k,**stats,**result,sha256=sha256(data).hexdigest()))
        for axis,label,ok in groups:
            result=measure(s[ok],v[ok],truth[ok],p[ok],delta[ok])
            out['groups'].append(dict(**k,axis=axis,key=label,**result))
