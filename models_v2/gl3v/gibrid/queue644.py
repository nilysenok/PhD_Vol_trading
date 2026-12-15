"""К647. Response relative to the stock's earlier intraday pattern."""
import numpy as np
from . import queue642 as parent
from .queue642 import (PARENTS,CHANNELS,MODES,MODELS,RULES,PAIRS,admissible,
                       outcomes,split,panel_data)
from .queue639 import solve


def prior_mean(values,ready):
    sums = np.cumsum(values,axis=0)
    count = np.cumsum(ready,axis=0)
    result = np.zeros_like(values)
    result[1:] = sums[:-1]/(count[:-1,...,None]+22.)
    return result


def responses(raw):
    a,b = raw[:,:,:50:2],raw[:,:,1:50:2]
    ok = np.isfinite(a)&np.isfinite(b)
    v = np.where(np.isfinite(raw),raw,0.)
    power = (v*v).sum(axis=2)
    ready = ok&(power[:,:,None]>0.)
    scale = np.sqrt(np.where(power>0.,power,1.))[:,:,None]
    x,y = (np.where(ready,z,0.)/scale for z in (a,b))
    parts = np.stack((y*y-x*x,2.*x*y,y*abs(y),y*y+x*x),axis=3)
    if np.any(abs(parts[:,:,:,:3])>parts[:,:,:,3:]+1.e-12) or np.any(parts[:,:,:,3].sum(axis=2)>1.+1.e-12):
        raise ArithmeticError('energy')
    return parts,ready,prior_mean(parts,ready)


def paired(raw):
    def others(m):
        return m.sum(axis=1,keepdims=True)-m
    a,b = raw[:,:,:50:2],raw[:,:,1:50:2]
    ok = np.isfinite(a)&np.isfinite(b)
    n = others(ok)
    good = n>=8
    u,v = [others(np.where(ok,np.sign(x),0).astype(np.int64)) for x in (a,b)]
    both = good&(u*u>=2*n)&(v*v>=2*n)
    events = (good&(u*u>=4*n)&(v*v<n),both&(u*v>0),both&(u*v<0))
    now,ready,typical = responses(raw)
    donors = others(ready)
    parts = now-typical
    deviation = np.where(ready[:,:,:,None],parts,0.)
    peer = others(deviation)/np.maximum(1,donors)[:,:,:,None]
    out = np.zeros((*a.shape[:2],3,6))
    for j,fired in enumerate(events):
        if (fired&(donors==0)).any():
            raise ValueError('empty donors')
        take = ready&fired
        direction = np.sign(v) if j==2 else 1.
        out[:,:,j,0] = take.sum(axis=2)
        for k,r in enumerate([parts,typical,now,None,peer],start=1):
            values = parts[:,:,:,3] if r is None else direction*r[:,:,:,j]
            out[:,:,j,k] = np.where(take,values,0.).sum(axis=2)
    if not np.isfinite(out).all():
        raise ValueError('responses')
    np.testing.assert_allclose(out[:,:,:,1]+out[:,:,:,2],out[:,:,:,3],atol=1.e-12)
    return out.reshape(len(a),17,18)


def signals(clock,axis,days,values):
    x,stamp = parent.signals(clock,days)
    z = np.zeros((*stamp.shape,18))
    t,i = np.where(~np.isnat(stamp))
    ids = axis.searchsorted(stamp[t,i])
    if not np.array_equal(axis[ids],stamp[t,i]):
        raise ValueError('previous')
    z[t,i] = values[ids,i]
    return np.concatenate([x,z],axis=2),stamp


def sample(names,days,x,y,v,classes,xp=None,issued=None):
    use = admissible(names,y,v)
    i,j = np.where(use)
    ratio = y[use]/xp[use] if xp is not None else np.zeros(len(i))
    c = np.stack([y[use]/issued[k+'C'][use] for k in CHANNELS],axis=1) if issued is not None else np.zeros((len(i),3))
    return days[i],v[use],j,classes[use],ratio,x[use],c


def merged(archive,cut):
    if not archive:
        z = np.empty(0,int)
        return (np.empty(0,'datetime64[D]'),np.empty(0,'datetime64[D]'),z,
                np.empty((0,6),int),np.empty(0),np.empty((0,32)),np.empty((0,3)))
    data = tuple(np.concatenate(t) for t in zip(*archive))
    s,v = data[:2]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any():
        raise ValueError('maturity')
    return data


def prepare(data,j,mode):
    s,v,ids,label,r,x,price = data
    ix = 15+6*j+'RLGEU'.index(mode)
    ready = x[:,14+6*j]>0
    n = np.bincount(ids[ready],minlength=17)
    center = np.bincount(ids[ready],weights=x[ready,ix],minlength=17)/np.maximum(n,1)
    vary = np.array([n[i]>1 and np.ptp(x[ready&(ids==i),ix])>1.e-12 for i in range(17)])
    ok = ready&vary[ids]
    day,row,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    return ix,n,center,vary,ok,len(day),1./count[row]


def slopes(data,descriptor,j,mode):
    ix,n,center,vary,ok,dates,w = descriptor
    if dates<22 or mode=='C':
        return 0.,0.,0.
    z = data[5][ok,ix]-center[data[2][ok]]
    rms = np.sqrt(np.sum(w*z*z)/w.sum())
    z = z/rms
    theta,_,err = solve(z,data[6][ok,j],w)
    return rms,theta,err


def apply(clock,archive,cut,x,base,h):
    data = merged(archive,cut)
    raw = [t[:5] for t in archive]
    old,probs,_ = parent.apply(clock,raw,cut,x[:,:,:14],base,h)
    pred,changes,params = dict(base),{},[]
    for j,channel in enumerate(CHANNELS):
        root = channel+'R'
        measured = x[:,:,14+6*j]>0
        observed = measured.sum(axis=0)
        missing = ((x[:,:,2+j]>0)&~measured).sum(axis=0)
        for mode in MODES:
            key = channel+mode
            info = prepare(data,j,mode if mode!='C' else 'R')
            ix,n,center,vary,ok,dates,w = info
            scale,theta,kkt = slopes(data,info,j,mode)
            b = np.zeros(x.shape[:2])
            if scale>0.:
                b = np.where(vary&measured,theta*((x[:,:,ix]-center)/scale),0.)
            capped = (abs(b)>.5).sum(axis=0)
            b = np.clip(b,-.5,.5)
            pred[key] = old[root]/(1.+b)
            changes[key] = j,b
            for i in range(17):
                params.append(dict(rule=key,index=i,n=int(n[i]) if mode!='C' else 0,
                    center=center[i] if mode!='C' else 0.,days=dates if mode!='C' else 0,
                    varying=int(mode!='C' and vary[i]),scale=scale,theta=theta,
                    observed=observed[i],missing=missing[i],kkt=kkt,capped=capped[i],
                    changed=int((pred[key][:,i]!=old[root][:,i]).sum()),
                    last=str(data[1].max()) if len(data[1]) else ''))
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,probs,params,changes


def diagnostic(classes,y,pred,key,change):
    j,b = change
    ok = y>0.
    w = ok/(17.*ok.sum(axis=0))
    hit = classes[:,:,j]==1
    r = np.where(ok,y/pred[key[0]+'C'],0.)
    cost = b-np.log1p(b)
    linear = (1.-r)*b
    gain = linear-cost
    return dict(hit=np.sum(w*hit*gain),rest=np.sum(w*~hit*gain),
                linear=np.sum(w*linear),cost=np.sum(w*cost))
