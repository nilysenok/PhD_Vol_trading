"""К646. Four distinct participants in the size of an external impulse."""
import numpy as np
from . import queue642 as parent
from .queue642 import (PARENTS,CHANNELS,MODES,MODELS,RULES,PAIRS,admissible,
                       outcomes,split,panel_data)
from .queue639 import solve


def moment(x,y,n,j):
    # Coefficient of t^4 or t^3 u. Reverse time for the reversal.
    if j==2:
        x,y = y,x
    a,b,c,d,e,f,g,q = np.zeros((8,len(n)))
    for u,v in zip(x.T,y.T):
        g += u*f+v*c
        f += u*e+v*b
        e += u*d+v*a
        d += v
        q += u*c
        c += u*b
        b += u*a
        a += u
    denom = n*(n-1)*(n-2)*(n-3)
    if j==0:
        return 24.*q/denom
    return (6. if j==1 else -6.)*g/denom


def paired(raw):
    a,b = raw[:,:,:50:2],raw[:,:,1:50:2]
    ok = np.isfinite(a)&np.isfinite(b)
    def others(m):
        return m.sum(axis=1,keepdims=True)-m
    n = others(ok)
    good = n>=8
    u,v = [others(np.where(ok,np.sign(x),0).astype(np.int64)) for x in (a,b)]
    both = good&(u*u>=2*n)&(v*v>=2*n)
    events = (good&(u*u>=4*n)&(v*v<n),both&(u*v>0),both&(u*v<0))
    sign = (-1)**np.arange(17)
    out = np.zeros((*a.shape[:2],3,4))
    for j,fired in enumerate(events):
        t,i,k = np.where(fired)
        ns = n[t,i,k]
        present = ok[t,:,k]&(np.arange(17)!=i[:,None])
        x,y = [np.where(present,z[t,:,k],0.) for z in (a,b)]
        factor = np.sqrt((x*x+y*y).sum(axis=1)/ns)
        x,y = x/factor[:,None],y/factor[:,None]
        main = moment(x,y,ns,j)
        flip = moment(x*sign,y*sign,ns,j)
        mx,my = x.sum(axis=1)/ns,y.sum(axis=1)/ns
        repeat = (mx**4,mx**3*my,-mx*my**3)[j]
        energy = ((x*x+y*y)**2).sum(axis=1)/ns**2
        np.add.at(out,(t,i,np.full_like(i,j)),np.stack((main,flip,repeat,energy),axis=1))
        out[:,:,j] /= np.maximum(1,fired.sum(axis=2))[:,:,None]
    if not np.isfinite(out).all():
        raise ValueError('moments')
    return out.reshape(len(a),17,12)


def signals(clock,axis,days,values):
    x,stamp = parent.signals(clock,days)
    z = np.zeros((*stamp.shape,12))
    t,i = np.where(~np.isnat(stamp))
    ids = axis.searchsorted(stamp[t,i])
    if not np.array_equal(axis[ids],stamp[t,i]):
        raise ValueError('previous')
    z[t,i] = values[ids,i]
    return np.concatenate([x,z],axis=2),stamp


def sample(names,days,x,y,v,classes,xp=None):
    use = admissible(names,y,v)
    i,j = np.where(use)
    ratio = y[use]/xp[use] if xp is not None else np.zeros(len(i))
    return days[i],v[use],j,classes[use],ratio,x[use]


def merged(archive,cut):
    if not archive:
        z = np.empty(0,int)
        return (np.empty(0,'datetime64[D]'),np.empty(0,'datetime64[D]'),z,
                np.empty((0,6),int),np.empty(0),np.empty((0,26)))
    data = tuple(np.concatenate(t) for t in zip(*archive))
    s,v = data[:2]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any():
        raise ValueError('maturity')
    return data


def prepare(data,j,mode):
    s,v,ids,label,r,x = data
    ix = 14+4*j+'RLGE'.index(mode if mode!='U' else 'R')
    ready = (x[:,2+j]>0)&(label[:,j]==1)
    n = np.bincount(ids[ready],minlength=17)
    center = np.bincount(ids[ready],weights=x[ready,ix],minlength=17)/np.maximum(n,1)
    vary = np.array([n[i]>1 and np.ptp(x[ready&(ids==i),ix])>1.e-12 for i in range(17)])
    ok = ready&vary[ids]
    day,row,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    return ix,n,center,vary,ok,len(day),1./count[row]


def slopes(data,mu,descriptor,mode):
    ix,n,center,vary,ok,dates,w = descriptor
    local = np.zeros(17)
    if dates<22 or mode=='C':
        return 0.,0.,local,0.
    ids = data[2][ok]
    r = data[4][ok]/mu[ids,1]
    z = data[5][ok,ix]-center[ids]
    rms = np.sqrt(np.sum(w*z*z)/w.sum())
    z = z/rms
    theta,_,err = solve(z,r,w)
    if mode!='U':
        for i in np.flatnonzero(vary):
            own = ids==i
            local[i],_,kkt = solve(z[own],r[own],np.ones(own.sum()))
            err = max(err,kkt)
    return rms,theta,local,err


def apply(clock,archive,cut,x,base,h):
    data = merged(archive,cut)
    raw = [t[:5] for t in archive]
    old,probs,_ = parent.apply(clock,raw,cut,x[:,:,:14],base,h)
    pred,changes,params = dict(base),{},[]
    for j,channel in enumerate(CHANNELS):
        root = channel+'R'
        _,p,pi = probs[root]
        _,mu,_ = parent.intensity(data[2],data[3][:,j],data[4])
        for mode in MODES:
            key = channel+mode
            info = prepare(data,j,mode if mode!='C' else 'R')
            ix,n,center,vary,ok,dates,w = info
            scale,theta,local,kkt = slopes(data,mu,info,mode)
            b = np.zeros(x.shape[:2])
            if scale>0.:
                alpha = n/(n+22.) if mode!='U' else np.zeros(17)
                beta = (1.-alpha)*theta+alpha*local
                b = np.where(vary&(x[:,:,2+j]>0),(x[:,:,ix]-center)/scale*beta,0.)
            capped = (abs(b)>.5).sum(axis=0)
            b = np.clip(b,-.5,.5)
            val = p[:,:,0]*mu[:,0]+p[:,:,1]*mu[:,1]/(1.+b)+p[:,:,2]*mu[:,2]
            pred[key] = np.where(b==0.,old[root],base['XP']*val/(pi*mu).sum(axis=1))
            changes[key] = (j,b,mu[:,1])
            for i in range(17):
                params.append(dict(rule=key,index=i,n=int(n[i]) if mode!='C' else 0,
                    center=center[i] if mode!='C' else 0.,days=dates if mode!='C' else 0,
                    varying=int(mode!='C' and vary[i]),scale=scale,theta=theta,
                    local=local[i],kkt=kkt,capped=capped[i],
                    changed=int((pred[key][:,i]!=old[root][:,i]).sum()),
                    last=str(data[1].max()) if len(data[1]) else ''))
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,probs,params,changes


def diagnostic(classes,y,pred,key,change):
    j,b,mu = change
    ok = y>0.
    w = ok/(17.*ok.sum(axis=0))
    hit = classes[:,:,j]==1
    r = np.where(ok,y/pred['XP'],0.)/mu
    size = np.log1p(b)-r*b
    c = pred[key[0]+'C']
    t = c/pred[key]-1.
    gain = np.log1p(t)-np.where(ok,y/c,0.)*t
    return dict(hit=np.sum(w*hit*gain),rest=np.sum(w*~hit*gain),
                size=np.sum(w*hit*size))
