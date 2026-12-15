"""К635. One early fact measured against a contemporaneous term structure."""
import numpy as np
from .queue631 import align,train,fit,loadings,CHANNELS,DATES,OTHER,PARENTS,admissible

MODES = 'RLFEGWZ'
MODELS = ('A',)+tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LFEGWZ']+['A']]


def elements(y,f,a):
    scale = np.maximum(y,np.maximum(f,a))
    ys,fs,aa = y/scale,f/scale,a/scale
    z,u,d = (ys-fs)/(ys+fs),(ys-aa)/(ys+aa),(fs-aa)/(fs+aa)
    err = np.abs((u-z)-2.*ys*(fs-aa)/((ys+fs)*(ys+aa)))
    if not (np.isfinite(err)&(err<1.e-12)).all():
        raise ValueError('identity')
    upper = np.minimum(np.maximum(z,0.),np.maximum(u,0.))
    lower = np.minimum(np.maximum(-z,0.),np.maximum(-u,0.))
    cross = (y>a).astype(float)-(y>f)
    return (upper-lower,(u-z)*.5,cross),(d,d,np.sign(f-a)),(z,z,2.*(y>f)-1.),err


def aggregate(data):
    market,private,flip = data
    m = market[:,OTHER].mean(axis=-1)
    i = (private-private[:,OTHER].mean(axis=-1))*.5
    b = flip[:,OTHER]
    breadth = b.mean(axis=-1)
    def cov(second):
        return (b[:-1]*second).mean(axis=-1)-breadth[:-1]*breadth[1:]
    table = np.zeros((len(m),17,6))
    table[:,:,:4] = np.stack((m,i,market,np.roll(i,-1,axis=1)),axis=2)
    table[1:,:,4] = cov(b[1:])
    table[1:,:,5] = cov(np.roll(b[1:],-1,axis=2))
    if not (np.isfinite(table)&(abs(table)<=1.)).all():
        raise ValueError('range')
    return np.concatenate((np.zeros((3,17,6)),table.cumsum(axis=0)))


def window(agg,end,n):
    i = np.arange(17)
    first = end-n
    mean = (agg[end,i]-agg[first,i])/n[:,:,None]
    pairs = (agg[end,i]-agg[first+1,i])/(n-1)[:,:,None]
    last = agg[end,i]-agg[end-1,i]
    return np.stack((mean[:,:,0],mean[:,:,2],last[:,:,0],
                     mean[:,:,1],mean[:,:,3],last[:,:,1],
                     pairs[:,:,4],pairs[:,:,5],last[:,:,4]),axis=-1)


def signals(days,rv,names,xp,queries):
    j,one,count,p,o,dates = align(days,rv,names,queries)
    if any(v.shape!=rv.shape for v in xp.values()):
        raise ValueError('archive')
    limit = count[-1]
    j,one = j[:limit],one[:limit]
    if any(not (np.isfinite(v[j])&(v[j]>0.)).all() for v in xp.values()):
        raise ValueError('archive values')
    raw,slope,first,error = elements(rv[one],xp[1][j],xp[5][j])
    agg = aggregate(raw)
    n = np.maximum(o,2)
    features = np.zeros((len(queries),17,21))
    features[:,:,0] = o
    features[:,:,1] = p
    features[:,:,2] = o/21.
    features[:,:,3:12] = window(agg,p+o+2,n)
    features[:,:,12:15] = window(aggregate(slope),p+o+2,n)[:,:,::3]
    w = np.minimum(p,o)
    features[:,:,15:18] = window(agg,p+2,np.maximum(2,w))[:,:,::3]
    features[:,:,15:18][w<2] = 0.
    features[:,:,18:] = window(aggregate(first),p+o+2,n)[:,:,::3]
    features[:,:,2:][o<2] = 0.
    stats = dict(origins=limit,first=len(np.unique(one)),active=int((o>=2).sum()),
                 previous=int((w>=2).sum()),matched=int(((w>=2)&(w==o)).sum()),
                 records=raw[0].size,flips=int((raw[2]!=0.).sum()),
                 above=int((raw[0]>0.).sum()),below=int((raw[0]<0.).sum()),
                 flip_days=int((raw[2]!=0.).any(axis=1).sum()),error=error.max(initial=0.))
    return features,dates,stats


def index(k):
    if k=='A':
        return 2
    i = CHANNELS.index(k[0])
    if k[1]=='Z':
        return 18+i
    if k[1]=='W':
        return 15+i
    if k[1]=='E':
        return 12+i
    return 3+3*i+'RLF'.index('R' if k[1]=='G' else k[1])


def loadings(b,common):
    if common:
        return np.full(17,b[0])
    return (b[0]+b[1:])/np.sqrt(2.)


def fit(x,r,w,ids,common):
    g = w*(r-1.)*x
    a = np.zeros(18)
    a[0] = g.sum()
    if not common:
        a[1:] = np.bincount(ids,weights=g,minlength=17)
        a /= np.sqrt(2.)
    d = np.linalg.norm(a)
    direction = -a/d if d else a
    z = x*loadings(direction,common)[ids]
    energy = np.sum(w*z*z)
    t = min(.5,d/(22.+4.*energy))
    b = t*z
    delta = np.sum(w*(r*b-np.log1p(b)))
    if not np.isfinite(delta) or delta> -t*d+2.*energy*t*t+1.e-9:
        raise ArithmeticError('bound')
    return t*direction,d,energy,t,delta


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    n,last = 0,''
    if archive:
        s,v,w,ids,xx,r = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
    for k in MODELS:
        common = k.endswith('G')
        i = index(k)
        if n>=22:
            b,d,a,t,delta = fit(xx[:,i],r,w,ids,common)
        else:
            b,d,a,t,delta = np.zeros(18),0.,0.,0.,0.
        params.append(dict(rule=k,active_days=n,last=last,norm=d,energy=a,step=t,
                           delta=delta,**{'b'+str(j):v for j,v in enumerate(b)}))
        beta = loadings(b,common)
        den = 1.+x[:,:,i]*beta
        if not (np.isfinite(den)&(den>=.5-1.e-14)&(den<=1.5+1.e-14)).all():
            raise ArithmeticError('domain')
        pred[k] = base['XP']/den
        if control is not None:
            for first in control:
                n0 = len(first)
                np.testing.assert_array_equal(pred[k][:n0],base['XP'][:n0]/(1.+first[:,:,i]*beta))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params
