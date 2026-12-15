"""К634. One fact per origin, multiple tasks and a matched past window."""
import numpy as np
from .cross620 import completed,PARENTS,admissible
from .net624 import OTHER
from .queue630 import fit,loadings,CHANNELS,DATES

MODES = 'RLFEGW'
MODELS = ('A',)+tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LFEGW']+['A']]


def align(days,rv,names,queries):
    early = completed(days,rv,names)[1]
    j = np.flatnonzero(early>=0)
    one = early[j]
    if (one<=j).any() or (np.diff(one)<=0).any():
        raise ValueError('order')
    count = np.searchsorted(days[one],queries)
    clock = np.vstack([np.zeros((1,17),int),np.cumsum(np.isfinite(rv),axis=0)])
    before = clock[days.searchsorted(queries)]
    at = clock[j+1]
    finished = np.column_stack([np.searchsorted(a,b-22,side='right') for a,b in zip(at.T,before.T)])
    finished = np.minimum(count[:,None],finished)
    pending = count[:,None]-finished
    if pending.max(initial=0)>21 or pending.min(initial=0)<0:
        raise ValueError('queue')
    ids = np.stack((j,one),axis=-1)
    stamp = np.vstack((days[ids],np.array([['NaT','NaT']],dtype='datetime64[D]')))
    o = stamp[np.where(pending>0,count[:,None]-1,-1)]
    p = stamp[finished-1]
    dates = np.concatenate((o,p),axis=2)
    if np.any(dates>=queries[:,None,None]):
        raise ValueError('maturity')
    return j,one,count,finished,pending,dates


def raw(rv,xp,j,one):
    y,f = rv[one],xp[1][j]
    r = y/f
    l = (r-1.)/(r+1.)
    m = np.mean(l[:,OTHER],axis=-1)
    d = (l-m)*.5
    positive = (y>f)[:,OTHER]
    breadth = np.mean(positive,axis=-1)
    product = breadth[1:]*breadth[:-1]
    def overlap(second):
        return 4.*(np.mean(positive[:-1]&second,axis=-1)-product)
    pairs = np.stack((overlap(positive[1:]),overlap(np.roll(positive[1:],-1,axis=2)),product),axis=-1)
    x = np.zeros((len(j),17,8))
    x[:,:,:5] = np.stack((m,d,l,np.roll(d,-1,axis=1),abs(m)),axis=-1)
    x[1:,:,5:] = pairs
    if not (np.isfinite(x)&(abs(x)<=1.)).all():
        raise ValueError('channels')
    return x


def window(agg,end,n):
    i = np.arange(17)
    first,half = end-n,n//2
    def total(a,b):
        return agg[b,i]-agg[a,i]
    mean = total(first,end)/n[:,:,None]
    contrast = (total(end-half,end)-total(first,first+half))/(2*half[:,:,None])
    adj = total(first+1,end)/(n-1)[:,:,None]
    last = total(end-1,end)
    prev = total(end-2,end-1)
    return np.stack((mean[:,:,0],mean[:,:,2],last[:,:,0],
                     contrast[:,:,1],contrast[:,:,3],(last[:,:,1]-prev[:,:,1])*.5,
                     adj[:,:,5],adj[:,:,6],last[:,:,5],
                     mean[:,:,4],mean[:,:,1],adj[:,:,7]),axis=-1)


def signals(days,rv,names,xp,queries):
    j,one,count,p,o,dates = align(days,rv,names,queries)
    raw_x = raw(rv,xp,j,one)
    agg = np.concatenate((np.zeros((3,17,8)),raw_x.cumsum(axis=0)))
    features = np.zeros((len(queries),17,18))
    features[:,:,0] = o
    features[:,:,1] = p
    features[:,:,2] = o/21.
    features[:,:,3:15] = window(agg,p+o+2,np.maximum(2,o))
    w = np.minimum(p,o)
    features[:,:,15:] = window(agg,p+2,np.maximum(2,w))[:,:,::3][:,:,:3]
    features[:,:,15:][w<2] = 0.
    features[:,:,2:][o<2] = 0.
    n = count[-1]
    stats = dict(origins=n,first=len(np.unique(one[:n])),active=int((o>=2).sum()),
                 previous=int((w>=2).sum()),matched=int(((w>=2)&(w==o)).sum()))
    return features,dates,stats


def train(names,days,features,y,v,base):
    ok = admissible(names,y,v)&(features[:,:,0]>=2)
    i,j = np.where(ok)
    return days[i],v[ok],1./ok.sum(axis=1)[i],j,features[ok],y[ok]/base['XP'][ok]


def index(k):
    if k=='A':
        return 2
    i = CHANNELS.index(k[0])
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
