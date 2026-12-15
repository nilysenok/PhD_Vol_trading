"""К627. Fixed-concentration donor attribution on the S01 prefixes."""
import numpy as np
from .load622 import PARENTS,train,scales,standard,admissible,solve
from .joint614 import BREAK

CHANNELS = 'LJC'
MODELS = ('A','G')+tuple(a+k for a in CHANNELS for k in 'RCEK')
RULES = PARENTS+MODELS
PAIRS = [('A','XP'),('G','A')]+[(a+'R','G') for a in CHANNELS]
IDS = np.arange(17)
OTHER = np.stack([IDS[IDS!=i] for i in IDS])


def states(panel,names):
    def matrix(k):
        return panel.pivot(index='date',columns='ticker',values=k)[names]
    rv = matrix('rv')
    d = rv.index.to_numpy('datetime64[D]')
    y = rv.to_numpy(float)
    jumps = matrix('jump').to_numpy(float)
    present = panel.assign(present=1).pivot(index='date',columns='ticker',values='present')[names]
    missing = present.isna().any(axis=1).to_numpy()
    pos = (np.isfinite(y)&(y>0)).all(axis=1)&(d!=BREAK)
    active = pos&np.r_[False,pos[:-1]]&np.isfinite(jumps).all(axis=1)
    u,j = np.zeros_like(y),np.zeros_like(y)
    i = np.flatnonzero(active)
    u[i] = (y[i]-y[i-1])/(y[i]+y[i-1])
    j[i] = jumps[i]/y[i]
    return d,u,j,active,np.r_[0,np.cumsum(missing)]


def graph(st,cut,h):
    d,u,j,active,gaps = st
    ix = np.arange(max(0,d.searchsorted(cut)-h-1))
    v = ix+h+1
    keep = active[ix]&active[v]&(gaps[v+1]==gaps[ix])
    ix,v = ix[keep],v[keep]
    left = np.stack((u[v],u[v],u[ix]))
    right = np.stack((u[ix],j[ix],u[ix]))
    left -= left.mean(axis=2,keepdims=True)
    right -= right.mean(axis=2,keepdims=True)
    prod = np.einsum('kti,ktj->kij',left,right)
    norm = np.linalg.norm(left,axis=1)[:,:,None]*np.linalg.norm(right,axis=1)[:,None,:]
    cosine = np.divide(prod,norm,out=np.zeros_like(prod),where=norm>0)
    weights = np.exp(cosine)
    weights[:,IDS,IDS] = 0.
    weights /= weights.sum(axis=2,keepdims=True)
    return weights,len(v),str(d[v[-1]]) if len(v) else ''


def summary(a,b,w):
    src = np.stack((a[:,OTHER],b[:,OTHER],(a[:,:,None]-a[:,OTHER])**2),axis=2)
    mean = src.mean(axis=-1)
    centered = src-mean[...,None]
    weights = w[:,IDS[:,None],OTHER]
    z = np.einsum('kij,tikj->tik',weights,centered)
    control = np.einsum('kij,tikj->tik',weights,np.roll(centered,-1,axis=-1))
    return mean,z,control


def signals(st,cut,dates,h):
    d,u,j,active,gaps = st
    w,n,last = graph(st,cut,h)
    if (dates<cut).any():
        raise ValueError('query before cut')
    i = d.searchsorted(dates)-1
    if (i<1).any():
        raise ValueError('insufficient history')
    ok = active[i]&active[i-1]&(n>=22)
    a = i[ok]
    means,z,c = summary(u[a],j[a],w)
    old = summary(u[a-1],j[a-1],w)[1]
    result = np.zeros((len(dates),17,15))
    result[ok,:,0] = 1.
    result[ok,:,1] = u[a]
    result[ok,:,2] = j[a]
    result[ok,:,3:6] = means
    result[ok,:,6:] = np.stack((z,c,old),axis=-1).reshape(len(a),17,9)
    return result,np.stack((d[i],d[i-1]),axis=1),w,n,last


def design(features,base):
    b = np.log(base['T']/base['XP'])
    return np.concatenate((features[:,:,:1],b[:,:,None],features[:,:,1:]),axis=2)


def columns(rule):
    if rule=='A':
        return [1,2,3]
    if rule=='G':
        return list(range(1,7))
    j = 7+3*CHANNELS.index(rule[0])+'RCE'.index('R' if rule[-1]=='K' else rule[-1])
    return list(range(1,4 if rule[-1]=='K' else 7))+[j]


def apply(archive,cut,x,base):
    pred = dict(base)
    params,scale = [],[]
    n,last = 0,''
    if archive:
        s,v,j,raw,y,w = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
    for r in MODELS:
        cols = columns(r)
        if n>=22:
            a = raw[:,cols]
            mu,sd = scales(a,w)
            beta,grad = solve(standard(a,mu,sd),y,w)
        else:
            mu,sd = np.zeros((2,len(cols)))
            beta,grad = np.zeros(len(cols)+1),0.
        z = standard(x[:,:,cols],mu,sd)
        adj = np.einsum('tij,j->ti',z,beta)
        pred[r] = base['XP']*np.exp(np.where(x[:,:,0]>0,adj,0.))
        params.append(dict(rule=r,active_days=n,last=last,gradient=grad,
                           **{'b'+str(i):u for i,u in enumerate(np.pad(beta,(0,8-len(beta))))}))
        scale.extend(dict(rule=r,col=k+1,mu=m,sd=u) for k,(m,u) in enumerate(zip(mu,sd)))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('prediction')
    return pred,params,scale
