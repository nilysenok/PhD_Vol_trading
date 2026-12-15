"""К625. Pooled calibration followed by shrinkage of own FX responses."""
import numpy as np
from .fix621 import PARENTS,CHANNELS,signals,currency,design,admissible,solve

MODELS = ('A','G','F')+tuple(a+k for a in CHANNELS for k in 'RCLK')
RULES = PARENTS+MODELS
LABELS = ['b','V','D','R','VL','DL','RL']
PAIRS = [('A','OR'),('G','A'),('F','G')]+[(a+'R','F') for a in CHANNELS]


def train(names,days,x,y,v,f):
    ok = admissible(names,y,v)&(x[:,:,0]>0)
    i,j = np.where(ok)
    return days[i],v[ok],j,x[ok],y[ok]/f[ok],1./ok.sum(axis=1)[i]


def scales(x,w):
    mu = np.average(x,weights=w,axis=0)
    sd = np.sqrt(np.average((x-mu)**2,weights=w,axis=0))
    sd[np.ptp(x,axis=0)==0.] = 0.
    return mu,sd


def standard(x,mu,sd):
    vals = np.divide(x-mu,sd,out=np.zeros_like(x),where=sd>0.)
    return np.concatenate([np.ones((*x.shape[:-1],1)),vals],axis=-1)


def component(r,kind):
    if kind=='V':
        return np.minimum(r,1.)-1.
    if kind=='R':
        return np.maximum(r-1.,0.)
    return r-1.


def load(r,x,q,j,day):
    if not len(j):
        return np.zeros((3,17))
    within = q-(np.bincount(day,weights=q)/np.bincount(day))[day]
    score = np.bincount(j,weights=within*x,minlength=17)
    info = np.bincount(j,weights=x*x*r,minlength=17)
    a = score/(22.+info)
    return score,info,a-a.mean()


def apply(archive,cut,x,base,names):
    pred = dict(base)
    params,personal = [],[]
    s,v = np.empty((2,0),dtype='datetime64[D]')
    j = np.empty(0,dtype=int)
    raw,y,w = np.empty((0,8)),np.empty(0),np.empty(0)
    if archive:
        s,v,j,raw,y,w = [np.concatenate(t) for t in zip(*archive)]
    if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
        raise ValueError('maturity')
    dates,day = np.unique(s,return_inverse=True)
    day = day.ravel()
    n = len(dates)
    active = (x[...,0]>0)&(n>=22)
    cols = [7,1,2,3,4,5,6]
    mu,sd = scales(raw[:,cols],w) if n>=22 else np.zeros((2,7))
    scale = [dict(column=k,mu=m,sd=u) for k,m,u in zip(LABELS,mu,sd)]
    z,new = standard(raw[:,cols],mu,sd),standard(x[...,cols],mu,sd)
    for rule,width in [('A',2),('G',5)]:
        beta,grad = solve(z[:,:width],y,w) if n>=22 else (np.zeros(width),0.)
        params.append(dict(rule=rule,active_days=n,last=str(v.max()) if len(v) else '',
                           gradient=grad,**{'b'+str(i):u for i,u in enumerate(np.pad(beta,(0,5-width)))}))
        adj = np.einsum('tij,j->ti',new[:,:,:width],beta)
        pred[rule] = base['OR']*np.exp(np.where(active,adj,0.))

    def estimate(rule,r,col,kind):
        stats = load(r,z[:,col],component(r,kind),j,day) if n>=22 else np.zeros((3,17))
        for t,(num,info,a) in zip(names,zip(*stats)):
            personal.append(dict(rule=rule,ticker=t,score=num,info=info,a=a))
        return stats[2]

    r = y*np.exp(-np.einsum('ij,j->i',z[:,:5],beta))
    c = estimate('F',r,0,'D')
    pred['F'] = pred['G']*np.exp(np.where(active,c,0.))
    r *= np.exp(-c[j])
    for col,k in enumerate(CHANNELS,start=2):
        a = estimate(k+'R',r,col,k)
        old = estimate(k+'L',r,col+3,k)
        reduced = 2 if k=='D' else col
        full = estimate(k+'K',r,reduced,'D')
        for suffix,idx,b in [('R',col,a),('C',col,np.roll(a,-1)),('L',col+3,old),('K',reduced,full)]:
            dz = np.where(active,new[:,:,idx]*b,0.)
            np.testing.assert_allclose(dz.mean(axis=1),0.,atol=1.e-12)
            pred[k+suffix] = pred['F']*np.exp(dz)
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('prediction')
    return pred,params,scale,personal
