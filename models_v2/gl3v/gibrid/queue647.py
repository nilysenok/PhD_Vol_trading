"""К650. Observation transitions before prices."""
import numpy as np
from .queue646 import (PARENTS, panel_data, admissible, masks, cosine, sample,
                       signals as previous, ready as prior_ready)
from .queue639 import solve
from .queue640 import split as decompose

CHANNELS = 'DQF'
MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]
BITS = 1 << np.arange(17)


def split(y,pred):
    aliases = dict(XP=pred['XP'])
    for k,j in zip(CHANNELS,'HAD'):
        aliases[j+'R'] = pred[k+'R']
    for k,row in zip(CHANNELS,decompose(y,aliases)):
        yield dict(row,signal=k+'R')


def events(raw):
    a,b = raw[:,:,:50:2],raw[:,:,1:50:2]
    donor = np.isfinite(a)
    out = []
    for mark in (donor&~np.isfinite(b),donor&(b==0.),
                 (a==0.)&np.isfinite(b)&(b!=0.)):
        f = (mark.sum(axis=1,keepdims=True)-mark)/16.
        out.extend(((f*f).mean(axis=-1),f.mean(axis=-1)))
    return np.stack(out,axis=-1)


def signals(axis,raw,days,cut):
    prior,stamps,net = previous(axis,raw,days,cut)
    k = axis.searchsorted(days)-1
    v = np.full((len(k),17,51),np.nan)
    v[k>=0] = raw[k[k>=0]]
    feat = np.concatenate((events(v),prior[:,:,[26,27,29]],
                           prior_ready(prior,0)[:,:,None]),axis=2)
    return feat,stamps,net


def ready(x,j):
    return x[...,9]>0.


def merged(archive,cut):
    if not archive:
        d = np.empty(0,'datetime64[D]')
        return d,d,np.empty(0,int),np.empty(0),np.empty((0,10))
    data = tuple(np.concatenate(t) for t in zip(*archive))
    s,v = data[:2]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any():
        raise ValueError('maturity')
    return data


def center(data,k):
    s,v,ids,r,x = data
    use = ready(x,0)
    n = np.bincount(ids[use],minlength=17)
    mu = np.bincount(ids[use],weights=x[use,k],minlength=17)/np.maximum(n,1)
    vary = np.array([n[i]>1 and np.ptp(x[use&(ids==i),k])>1.e-12 for i in range(17)])
    return mu,vary


def prepare(data,j,mode):
    s,v,ids,r,x = data
    a = 2*j+int(mode=='C')
    m = {'L':7,'U':8}.get(mode,6)
    mu,va = center(data,a)
    nu,vx = center(data,m)
    vary = va if mode=='E' else vx if mode=='G' else va&vx
    ok = ready(x,j)&vary[ids]
    n = np.bincount(ids[ok],minlength=17)
    day,row,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    return (a,m),n,(mu,nu),vary,ok,len(day),1./count[row]


def contrast(data,k):
    mu,_ = center(data,k)
    use = ready(data[4],0)
    return data[4][use,k]-mu[data[2][use]]


def second(x,r,w,base):
    u = (1.-2.*abs(base))*x
    bound = .5/np.max(abs(x))
    def score(b):
        return np.sum(w*u*(r-1./(1.+base+b*u)))+22.*b
    lo,hi = -bound,bound
    if score(0.)==0.:
        b = 0.
    elif score(lo)>=0.:
        b = lo
    elif score(hi)<=0.:
        b = hi
    else:
        for _ in range(64):
            mid = (lo+hi)*.5
            v = score(mid)
            if v==0.:
                lo = hi = mid
                break
            if v>0.:
                hi = mid
            else:
                lo = mid
        b = (lo+hi)*.5
    kkt = abs(score(b))
    if (b==-bound and score(b)>=0.) or (b==bound and score(b)<=0.):
        kkt = 0.
    tol = 1.e-9*(1.+np.sum(w*abs(u)*(r+2.))+22.*abs(b))
    if not kkt<=tol:
        raise ArithmeticError('KKT')
    return b,kkt


def apply(archive,cut,x,base):
    data = merged(archive,cut)
    s,v,ids,r,past = data
    pred,params = dict(base),[]
    for j,key in enumerate(CHANNELS):
        measured = ready(x,j)
        observed = measured.sum(axis=0)
        for mode in MODES:
            rule = key+mode
            (a,m),n,(mu,nu),vary,ok,dates,w = prepare(data,j,mode)
            b = np.zeros(x.shape[:2])
            ca = cm = np.zeros(17,int)
            scale = size = theta = gamma = kkt = kkt2 = 0.
            if dates>=22:
                train = np.zeros(len(w))
                if mode!='G':
                    z = past[ok,a]-mu[ids[ok]]
                    scale = np.sqrt(np.sum(w*z*z)/w.sum())
                    theta,_,kkt = solve(z/scale,r[ok],w)
                    train = np.clip(theta*(z/scale),-.5,.5)
                    raw = np.where(vary&measured,theta*((x[:,:,a]-mu)/scale),0.)
                    ca = (abs(raw)>.5).sum(axis=0)
                    b = np.clip(raw,-.5,.5)
                if mode!='E':
                    z = past[ok,m]-nu[ids[ok]]
                    size = np.sqrt(np.sum(w*z*z)/w.sum())
                    gamma,kkt2 = second(z/size,r[ok],w,train)
                    raw = np.where(vary&measured,gamma*((x[:,:,m]-nu)/size),0.)
                    cm = (abs(raw)>.5).sum(axis=0)
                    b = b+(1.-2.*abs(b))*np.clip(raw,-.5,.5)
            if abs(b).max()>.5+1.e-14:
                raise ArithmeticError('bound')
            pred[rule] = base['XP']/(1.+b)
            for i in range(17):
                params.append(dict(rule=rule,index=i,n=int(n[i]),center=mu[i],center2=nu[i],
                    days=dates,varying=int(vary[i]),scale=scale,theta=theta,size=size,gamma=gamma,
                    observed=observed[i],kkt=kkt,kkt2=kkt2,capped=ca[i],capped2=cm[i],
                    changed=int((pred[rule][:,i]!=base['XP'][:,i]).sum()),
                    last=str(v.max()) if len(v) else ''))
    for mode in ('QG','FG'):
        np.testing.assert_array_equal(pred['DG'],pred[mode])
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,params
