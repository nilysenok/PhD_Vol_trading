"""K764. Fixed-point path moments. Inputs end strictly before the request."""
import math
import numpy as np
from .queue759 import UNIT,BROKEN,even,window

RULES='ZIRCD'
TARGETS='HF'


def weights(h):
    den=[j*(j+1) for j in range(1,h+1)]
    scale=math.lcm(*den)
    return 22*scale,[scale//n for n in den]


def value(f,y):
    return even((22*y-f)*UNIT,22*y+f) if f>0 else 0


def impulses(raw):
    return np.array([value(f,y) for f,y in raw.reshape(-1,2).tolist()],dtype='<i8').reshape(raw.shape[:-1])


def matching(hist,s,h,full):
    tags=[]
    for d,_,_ in hist:
        k=d.searchsorted(s)[:,None]-np.arange(1,h+1)
        tags.append(np.where(k>=0,d[k.clip(min=0)].astype('i8'),-1))
    keys=np.stack(tags,axis=1)
    assert (keys<s[:,None,None].astype('i8')).all()
    same=(keys[:,:,None,:]==keys[:,None,:,:]).all(-1)
    same &= full[:,None,:] & (keys[:,:,-1:]!=-1)
    rows=np.arange(17)[:,None]
    donor=np.arange(17)[None,:]
    first=(donor-(donor>rows))%2==0
    return same & (rows!=donor) & first,same & (rows!=donor) & ~first


def prepare(hist,s,h,raw):
    full=(raw[...,0]>0).all(-1)
    a,b=matching(hist,s,h,full)
    size=np.minimum(a.sum(-1),b.sum(-1))
    ok=full&(size>=4)
    _,c=weights(h)
    u=impulses(raw)
    m=u[:,:,22:].sum(-1)
    e=(22*u[:,:,:h]-m[:,:,None]).astype(object)
    p=e@np.array(c,dtype=object)
    product=(a.astype(object)@p[...,None])[:,:,0]*(b.astype(object)@p[...,None])[:,:,0]
    return ok,int(size.min()),product,a.sum(-1)*b.sum(-1),m,u


def predict(info,k,h):
    ok,_,cross,counts,m,u=info
    scale,c=weights(h)
    den=UNIT*scale**2
    b=sum(t*t for t in c)
    out=np.empty((*k.shape,2,5),dtype='<i8')
    for s,i in np.ndindex(k.shape):
        mass=int(m[s,i])
        row=u[s,i].tolist()
        prior=b*sum((22*v-mass)**2 for v in row[22:])
        path=[a*(22*v-mass) for a,v in zip(c,row)]
        j=sum(t*t for t in path)
        p2=sum(path)**2
        common=(prior,22)
        if ok[s,i]:
            n=int(counts[s,i])
            common=(n*prior+max(int(cross[s,i]),0),23*n)
        vv=[(0,1),(prior,22),(prior+j,23),common,(prior+p2,23)]
        centre=(int(k[s,i])*scale-sum(c)*mass)**2
        for z,term in enumerate([0,centre]):
            out[s,i,z]=[even(t+term*d,d*den) for t,d in vv]
    if h==1:
        assert np.array_equal(out[...,2],out[...,4])
    return out


def realised(hist,s,h,k,m,valid,v):
    # This function is called after sealing all morning outputs for a block.
    scale,c=weights(h)
    den=UNIT*scale**2
    out=np.full((*k.shape,2),-1,dtype='<i8')
    missing=0
    for i,(d,y,ir) in enumerate(hist):
        for a in np.flatnonzero(valid[:,i]):
            origin=int(d.searchsorted(s[a]))
            end=origin+h
            assert d[origin]==s[a] and d[end]==v[a,i] and d[end-1]<v[a,i]
            u=0
            absent=False
            for j,t in enumerate(c,1):
                q=end-j
                f=int(y[q-22:q].sum()) if q>=22 else 0
                if f<=0 or ir and BROKEN in d[q-22:q+1]:
                    absent=True
                else:
                    u+=t*value(f,int(y[q]))
            missing+=int(absent)
            out[a,i]=[even((22*u-int(m[a,i])*sum(c))**2,den),
                      even((int(k[a,i])*scale-22*u)**2,den)]
    return out,missing


def parts(row,groups,axis,year,y,v,pred,keys):
    valid=y>=0
    w=valid.sum(0).tolist()
    assert min(w)>0
    date,idx=np.unique(v[valid],return_inverse=True)
    total=math.lcm(*w)
    divisor=17*total*UNIT**2
    weights=[total//w[j] for j in np.nonzero(valid)[1]]
    err=(pred[valid].astype(object)-y[valid,None].astype(object))**2
    err=err*np.asarray(weights,dtype=object)[:,None]
    fractions=err.sum(0)
    for j,key in enumerate(RULES):
        ref=0 if j==1 else 1
        delta=fractions[ref]-fractions[j]
        daily=np.zeros(len(date),dtype=object)
        np.add.at(daily,idx,err[:,ref]-err[:,j])
        assert sum(daily)==delta
        wins=sum(int(t*UNIT>divisor) for t in daily)
        sign=int(delta>0)-int(delta<0)
        flips=sum(int(sign*(delta-t)*UNIT < -divisor) for t in daily) if abs(delta)*UNIT>divisor else 0
        row.append(dict(**axis,rule=key,n=len(err),mse=fractions[j]/divisor,
                        gain=delta/divisor,dates=len(date),win=wins,flips=flips))
    if year:
        for name,codes in keys.items():
            vals=np.broadcast_to(codes,valid.shape)[valid]
            levels,idx=np.unique(vals,return_inverse=True)
            g=np.zeros((len(levels),5),dtype=object)
            np.add.at(g,idx,err)
            assert np.array_equal(g.sum(0),fractions)
            for label,n,values in zip(levels,np.bincount(idx),g):
                for code,d in zip(RULES,values):
                    groups.append(dict(**axis,rule=code,axis=name,key=label,n=n,mse=d/divisor))
