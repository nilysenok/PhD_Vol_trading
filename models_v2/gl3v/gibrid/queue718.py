"""K721. Fractions of the fixed donor roster. No price forecasts."""
from hashlib import sha256
import numpy as np
from .queue716 import prior_dates

CHANNELS='SVA'


def marks(r,h,p,q):
    if not (r.shape==h.shape==p.shape==q.shape and r.shape[-1]==16):
        raise ValueError('roster')
    valid=(r>=0)&(h>0)&(p>=0)&(q>=0)
    s=np.select([q<=p,2*q<=h,2*p<=h],[0,1,2],3)
    v=np.select([q<=4*p,2*q<=4*h,2*p<=h],[0,1,2],3)
    up=valid&(q>2*p)
    down=valid&(p>2*q)
    if np.any(up&down):
        raise ValueError('orientation')
    both=up.any(-1,keepdims=True)&down.any(-1,keepdims=True)
    old=np.select([r>h,4*r<h],[1,-1],0)
    new=np.select([up,down],[1,-1],0)
    a=np.select([~both|(new==0),old==new,old==-new],[0,1,2],3)
    code=np.where(valid[...,None],np.stack((s,v,a),axis=-1),4).astype('u1')
    if np.any(valid&(v>0)&(s==0)) or np.any(valid&(v==1)&(2*p>=h)):
        raise ValueError('base')
    return code


def panel(names,raw,axis,s,v,horizon,h):
    w=prior_dates(raw,axis,s,v,horizon)
    ix=axis.searchsorted(s)-1
    if np.any(ix<0):
        raise ValueError('prior day')
    counts=np.zeros((*v.shape,3,5),np.int64)
    stats=[]
    for i,name in enumerate(names):
        ok=~np.isnat(v[:,i])
        peer=np.arange(17)!=i
        p=raw[axis.searchsorted(w[ok,i])][:,peer]
        q=raw[axis.searchsorted(v[ok,i])][:,peer]
        c=marks(raw[ix[ok]][:,peer],h[ok][:,peer],p,q)
        counts[ok,i]=(c[...,None]==np.arange(5)).sum(1)
        missing=c[:,:,0]==4
        if not np.all((c==4)==missing[...,None]):
            raise ValueError('unknown')
        active=((c>0)&(c<4)).astype(int)
        cross=np.bincount((active@[4,2,1]).ravel(),minlength=8)
        if cross.sum()!=16*ok.sum() or cross[2]+cross[3]:
            raise ValueError('activity')
        stats.append(dict(ticker=name,pairs=ok.sum(),full=(~missing.any(1)).sum(),
                          partial=missing.any(1).sum(),unknown=missing.sum(),
                          sha256=sha256(c.tobytes()).hexdigest(),
                          **{'b%d'%j:n for j,n in enumerate(cross)}))
    np.testing.assert_array_equal(counts.sum(-1),np.repeat((16*~np.isnat(v))[...,None],3,axis=-1))
    return counts,stats


def contrast(x,c):
    totals=np.zeros((3,5),np.int64)
    np.add.at(totals,x,c)
    n=totals.sum(1)
    if not np.array_equal(n,16*np.bincount(x,minlength=3)):
        raise ValueError('counts')
    info={'x%dj%d'%(i,j):int(totals[i,j]) for i in range(3) for j in range(5)}
    info.update({'n%d'%i:int(t//16) for i,t in enumerate(n)})
    den=n[0]*n[1]
    info['bound']=(totals[0,4]*n[1]+totals[1,4]*n[0])/den if den else None
    for kind,m in [('d',totals[:,2]-totals[:,1]),('e',totals[:,1:4].sum(1))]:
        num=m[1]*n[0]-m[0]*n[1]
        info[kind]=num/den if den else None
        info[kind+'sign']=int(np.sign(num)) if den else None
    return dict(pairs=len(x),**info)


def support(key,names,v,x,c,ask):
    ok=(~np.isnat(v))&(x<2)&(c[:,:,4]<16)
    counts=dict(origins=ok.any(1).sum(),pooled=len(np.unique(v[ok])))
    for i in range(2):
        counts['x'+str(i)]=len(np.unique(v[ok&(x==i)]))
    for j in range(4):
        counts['c'+str(j)]=len(np.unique(v[ok&(c[:,:,j]>0)]))
    ready=min(counts.values())>=2 and min(counts['origins'],counts['pooled'])>=22
    for i,name in enumerate(names):
        n=ok[:,i].sum()
        live=(ask[:,i]<2).sum()
        yield dict(**key,ticker=name,pairs=n,usable=live,**counts,active=int(ready and n>0 and live>0))
