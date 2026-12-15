"""К622. Signals for the still-open forecasts within one XP vintage."""
import numpy as np
from .revisions596 import logmean
from .trust609 import solve
from .joint614 import BREAK

CHANNELS = 'QNS'
PARENTS = ('B','XP','T','P','OR')
MODELS = ('F',)+tuple(k+j for k in CHANNELS for j in 'RKC')
RULES = PARENTS+MODELS


def signals(path,dates,h,base):
    xp,f = base['XP'],base['OR']
    b = np.log(base['T']/xp)
    features = np.zeros((*b.shape,3))
    pending = np.zeros_like(b,dtype=int)
    for i,(axis,_,hist,v) in enumerate(path):
        pos = axis.searchsorted(dates)
        left = pos[0]
        np.testing.assert_allclose(np.exp(logmean(hist[:,pos],v,h+1)),xp[:,i],rtol=1.e-13,atol=0.)
        rows = np.flatnonzero(pos>left)
        if not len(rows):
            continue
        pending[:,i] = np.minimum(h,pos-left)
        # Work by remaining steps k, never by realised target date.
        for k in range(1,h+1):
            use = rows[pos[rows]-left>h-k]
            if not len(use):
                continue
            origin = axis[pos[use]-1-h+k]
            j = dates.searchsorted(origin)
            if (j>=use).any() or (dates[j]!=origin).any():
                raise ValueError('origin')
            state = hist[:,pos[use]]
            for l,q in enumerate((xp[j,i],np.exp(logmean(state,v,k)),np.exp(logmean(state,v,k+1)))):
                features[use,i,l] += b[j,i]*(q/f[j,i]-1.)
    if not np.isfinite(features).all():
        raise ValueError('feature')
    return features,pending


def design(features,base):
    a,d,e = features.transpose(2,0,1)
    b = np.log(base['T']/base['XP'])
    def rel(x):
        return x-(x.sum(axis=1,keepdims=True)-x)/16.
    pressures = [a]
    for real,ctrl in ((d,e),(d-a,e-a),(rel(d-a),rel(e-a))):
        pressures.extend([real,ctrl,np.roll(real,-1,axis=1)])
    raw = b[:,:,None]*np.stack(pressures,axis=2)
    return raw/(1.+abs(raw))


def admissible(names,y,v):
    return np.isfinite(y)&(y>=0.)&~np.isnat(v)&~((np.array(names)=='IRAO')&(v==BREAK))


def train(names,dates,x,y,v,f):
    ok = admissible(names,y,v)
    i,j = np.where(ok)
    if (dates[i]>=v[ok]).any():
        raise ValueError('future')
    return dates[i],v[ok],x[ok],y[ok]/f[ok],1./ok.sum(axis=1)[i]


def apply(archive,cut,x,base):
    d = dict(base)
    beta,grad = np.zeros((2,len(MODELS)))
    n = 0
    last = ''
    if archive:
        s,v,V,y,w = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
        if n>=22:
            for i in range(len(MODELS)):
                b,grad[i] = solve(V[:,i:i+1],y,w)
                beta[i] = b[0]
    params = []
    for i,r in enumerate(MODELS):
        d[r] = base['OR']*np.exp(x[:,:,i]*beta[i])
        params.append(dict(rule=r,training_days=n,last=last,beta=beta[i],gradient=grad[i]))
    if tuple(d)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in d.values()):
        raise ValueError('forecast')
    return d,params
