"""К636. Within-name conditioning on the size of the open queue."""
import numpy as np
from .queue631 import align,train,fit,loadings,DATES,OTHER,PARENTS,admissible

CHANNELS = 'MJB'
MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]


def persistence(ind,shift):
    c = ind-ind.mean(axis=-1,keepdims=True)
    b = np.roll(c,-1,axis=-1) if shift else c
    n = len(ind)
    adj = np.mean(c[:-1]*b[1:]) * 4.
    pairs = (np.dot(c.sum(axis=0),b.sum(axis=0))-np.sum(c*b))/(4.*n*(n-1))
    return (adj-pairs)*.5,adj


def signals(days,rv,names,xp,queries):
    j,one,count,p,o,dates = align(days,rv,names,queries)
    limit = count[-1]
    j,one = j[:limit],one[:limit]
    y,f = rv[one],xp[1][j]
    q = xp['jump'][one]/y
    if not ((q>=0.)&(q<=1.)).all():
        raise ValueError('jump')
    r = y/f
    l = (r-1.)/(r+1.)
    m = np.mean(l[:,OTHER],axis=-1)
    d = (l-m)*.5
    positive = (y>f).astype(float)
    measures = np.stack((m,l,d*q,d*np.roll(q,-1,axis=1),d),axis=-1)
    agg = np.concatenate((np.zeros((1,17,5)),measures.cumsum(axis=0)))
    features = np.zeros((len(queries),17,12))
    features[:,:,0] = o
    features[:,:,1] = p
    for t,i in zip(*np.where(o>=2)):
        a,b = p[t,i],count[t]
        mm,ll,dd,wrong,plain = (agg[b,i]-agg[a,i])/(b-a)
        ind = positive[a:b,OTHER[i]]
        order,adj = persistence(ind,False)
        fake,_ = persistence(ind,True)
        features[t,i,3:] = mm,ll,m[b-1,i],dd,wrong,plain,order,fake,adj
    stats = dict(origins=limit,first=len(np.unique(one)),active=int((o>=2).sum()))
    return features,dates,stats


def cells(ids,xx,w):
    idx = ids*22+xx[:,0].astype(int)
    count = np.bincount(idx,minlength=17*22)
    mass = np.bincount(idx,weights=w,minlength=17*22)
    def weighted(col):
        return np.bincount(idx,weights=w*col,minlength=17*22)
    sums = np.column_stack([weighted(col) for col in xx[:,3:].T])
    mu = np.divide(sums,mass[:,None],out=np.zeros_like(sums,dtype=float),where=mass[:,None]>0.)
    if np.max(abs(xx[:,3:]),initial=0.)>1.+1.e-12:
        raise ValueError('range')
    if np.max(abs(np.column_stack([weighted(col) for col in ((xx[:,3:]-mu[idx])*.5).T])))>1.e-10:
        raise ArithmeticError('centering')
    rows = []
    for k in np.flatnonzero(count):
        rows.append(dict(ticker=k//22,o=k%22,count=count[k],weight=mass[k],
                         **{'x'+str(j):v for j,v in enumerate(mu[k])}))
    return count,mu,rows


def projected(xx,idx,count,mu):
    known = count[idx]>0
    x = xx[...,3:]*.5
    a = mu[idx]*.5
    residual = x-a
    np.testing.assert_allclose(residual+a,x,rtol=0.,atol=1.e-14)
    out = {}
    for i,k in enumerate(CHANNELS):
        for j,suffix in enumerate('RLE'):
            out[k+suffix] = np.where(known,residual[...,3*i+j],0.)
        out[k+'G'] = out[k+'R']
        out[k+'U'] = np.where(known,x[...,3*i],0.)
        out[k+'C'] = np.where(known,a[...,3*i],0.)
    return out


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    n,last = 0,''
    ids,xx,w = np.empty(0,dtype=int),np.empty((0,12)),np.empty(0)
    if archive:
        s,v,w,ids,xx,r = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
    count,mu,rows = cells(ids,xx,w)
    idx = 22*np.arange(17)+x[:,:,0].astype(int)
    stream = x.copy()
    stream[:,:,2] = count[idx]
    past = projected(xx,22*ids+xx[:,0].astype(int),count,mu)
    now = projected(x,idx,count,mu)
    checks = [projected(a,idx[:len(a)],count,mu) for a in (control or [])]
    for k in MODELS:
        common = k.endswith('G')
        if n>=22 and (k.endswith('R') or np.ptp(past[k])>0.):
            b,d,a,t,delta = fit(past[k],r,w,ids,common)
        else:
            b,d,a,t,delta = np.zeros(18),0.,0.,0.,0.
        params.append(dict(rule=k,active_days=n,last=last,norm=d,energy=a,step=t,
                           delta=delta,**{'b'+str(j):v for j,v in enumerate(b)}))
        beta = loadings(b,common)
        den = 1.+now[k]*beta
        if not (np.isfinite(den)&(den>=.5-1.e-14)&(den<=1.5+1.e-14)).all():
            raise ArithmeticError('domain')
        pred[k] = base['XP']/den
        for first in checks:
            n0 = len(first[k])
            np.testing.assert_array_equal(pred[k][:n0],base['XP'][:n0]/(1.+first[k]*beta))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,stream,rows
