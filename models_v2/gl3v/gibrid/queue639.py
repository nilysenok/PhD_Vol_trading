"""К642. Scalar residual projections in relative reciprocal coordinates."""
import numpy as np
from .queue636 import panel_data,signals,train,admissible,PARENTS,CHANNELS

MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]


def means(x,ids,w):
    n = np.bincount(ids,minlength=17)
    m = np.bincount(ids,weights=w,minlength=17)
    out = np.zeros((17,x.shape[1]))
    for j in range(x.shape[1]):
        np.divide(np.bincount(ids,weights=w*x[:,j],minlength=17),m,
                  out=out[:,j],where=m>0.)
    return n,m,out


def varying(x,ids):
    lo = np.full(17,np.inf)
    hi = np.full(17,-np.inf)
    np.minimum.at(lo,ids,x)
    np.maximum.at(hi,ids,x)
    return (hi>lo).any()


def residual(x,ids,w,mu,k):
    common = k[1]=='G'
    if common:
        mu = np.broadcast_to(np.sum(w[:,None]*x,axis=0)/w.sum(),mu.shape)
        ids = np.zeros_like(ids)
    i = 3*CHANNELS.index(k[0])
    j = i+{'L':1,'E':2}.get(k[1],0)
    a = x[:,j]
    z = a-mu[ids,j]
    if not varying(a,ids):
        return None
    gamma = 0.
    if k[1] in 'RLGU':
        if not varying(x[:,i+2],ids):
            return None
        e = x[:,i+2]-mu[ids,i+2]
        gamma = np.sum(w*e*z)/np.sum(w*e*e)
        z = z-e*gamma
        if abs(np.sum(w*e*z))>1.e-10:
            raise ArithmeticError('projection')
    if np.max(abs(np.bincount(ids,weights=w*z)))>1.e-10:
        raise ArithmeticError('group mean')
    energy = np.sum(w*z*z)
    if energy<=1.e-20*np.sum(w*a*a) or np.ptp(z)==0.:
        return None
    rms = np.sqrt(energy/w.sum())
    scale = 1. if k[1]=='U' else rms
    if k[1]!='U' and abs(np.sum(w*(z/scale)**2)/w.sum()-1.)>1.e-10:
        raise ArithmeticError('scale')
    def transfer(xx):
        return ((xx[:,:,5+j]-mu[:,j])-gamma*(xx[:,:,5+i+2]-mu[:,i+2]))/scale
    return z/scale,gamma,rms,scale,transfer


def solve(z,r,w):
    bound = .5/np.max(abs(z))
    def score(b):
        return np.sum(w*z*(r-1./(1.+b*z)))+22.*b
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
    tol = 1.e-9*(1.+np.sum(w*abs(z)*(r+2.))+22.*abs(b))
    if not kkt<=tol:
        raise ArithmeticError('KKT')
    return b,bound,kkt


def history(archive,cut):
    if not archive:
        return 0,'',np.empty(0),np.empty(0,int),np.empty((0,9)),np.empty(0)
    s,v,w,ids,xx,r = [np.concatenate(t) for t in zip(*archive)]
    if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
        raise ValueError('maturity')
    return len(np.unique(s)),str(v.max()) if len(v) else '',w,ids,xx[:,5:],r


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    n,last,w,ids,xx,r = history(archive,cut)
    count,mass,c = means(xx,ids,w)
    rows = [dict(ticker=i,count=count[i],weight=mass[i],
                 **{'x'+str(j):v for j,v in enumerate(c[i])}) for i in range(17)]
    for k in MODELS:
        q = residual(xx,ids,w,c,k) if n>=22 else None
        if q is None:
            gamma = rms = scale = theta = limit = kkt = 0.
        else:
            z,gamma,rms,scale,transfer = q
            theta,limit,kkt = solve(z,r,w)
        def issue(a):
            safe = (a[:,:,2]>0)&(count>0)
            b = np.where(safe,theta*transfer(a),0.) if q is not None else np.zeros(safe.shape)
            return base['XP'][:len(a)]/(1.+np.clip(b,-.5,.5)),int((abs(b)>.5).sum())
        pred[k],clipped = issue(x)
        for prefix in control or []:
            np.testing.assert_array_equal(pred[k][:len(prefix)],issue(prefix)[0])
        params.append(dict(rule=k,active_days=n,last=last,mass=w.sum(),gamma=gamma,
                           rms=rms,scale=scale,theta=theta,bound=limit,kkt=kkt,
                           clipped=clipped,identified=int(q is not None)))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,x,rows


def split(y,pred):
    ok = y>0.
    r = np.where(ok,y/pred['XP'],0.)
    def average(z):
        return np.sum(np.where(ok,z,0.),axis=0)/ok.sum(axis=0)
    ri = average(r)
    for k in CHANNELS:
        rule = k+'R'
        b = pred['XP']/pred[rule]-1.
        bi = average(b)
        level = (1.-ri.mean())*bi.mean()
        sorting = -average((r-ri.mean())*(b-bi.mean())).mean()
        within = -average((r-ri)*(b-bi)).mean()
        between = -np.mean((ri-ri.mean())*(bi-bi.mean()))
        cost = average(b-np.log1p(b)).mean()
        gain = average(np.log1p(b)-r*b).mean()
        if max(abs(sorting-within-between),abs(gain-level-sorting+cost))>1.e-11:
            raise ArithmeticError('identity')
        yield dict(signal=rule,level=level,sorting=sorting,cost=cost,within=within,
                   between=between,gain=gain)
