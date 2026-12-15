"""К633. Paired early answers on outstanding 22-session forecasts."""
import numpy as np
from .cross620 import completed,PARENTS,admissible
from .net624 import OTHER

CHANNELS = 'MIB'
MODES = 'RLFEG'
MODELS = ('A',)+tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LFEG']+['A']]
DATES = ('jo','vo','jp','vp')


def align(days,rv,names,queries):
    early = completed(days,rv,names)
    j = np.flatnonzero((early[1]>=0)&(early[5]>=0))
    one,five = early[1][j],early[5][j]
    if (one<=j).any() or (five<=one).any() or (np.diff(five)<=0).any():
        raise ValueError('pair order')
    count = np.searchsorted(days[five],queries)
    clock = np.vstack([np.zeros((1,17),int),np.cumsum(np.isfinite(rv),axis=0)])
    before = clock[days.searchsorted(queries)]
    at = clock[j+1]
    finished = np.column_stack([np.searchsorted(a,b-22,side='right') for a,b in zip(at.T,before.T)])
    finished = np.minimum(count[:,None],finished)
    pending = count[:,None]-finished
    if pending.max(initial=0)>17 or pending.min(initial=0)<0:
        raise ValueError('queue')
    ids = np.stack((j,five),axis=-1)
    stamp = np.vstack((days[ids],np.array([['NaT','NaT']],dtype='datetime64[D]')))
    o = stamp[np.where(pending>0,count[:,None]-1,-1)]
    p = stamp[finished-1]
    dates = np.concatenate((o,p),axis=2)
    if np.any(dates>=queries[:,None,None]):
        raise ValueError('maturity')
    return j,one,five,count,finished,pending,dates


def raw(rv,xp,j,one,five):
    u,v = rv[one],rv[five]
    a,b = xp[1][j],xp[5][j]
    def rel(y,f):
        r = y/f
        return (r-1.)/(r+1.)
    l,q = rel(u,a),rel(v,b)
    m = np.mean(l[:,OTHER],axis=-1)
    g = ((q-np.mean(q[:,OTHER],axis=-1))-(l-m))/4.
    y,z = (u>a)[:,OTHER],(v>b)[:,OTHER]
    def match(second):
        return 4.*(np.mean(y&second,axis=-1)-np.mean(y,axis=-1)*np.mean(second,axis=-1))
    first = np.stack((m,g,match(z)),axis=-1)
    wrong = np.roll(first,-1,axis=1)
    wrong[:,:,2] = match(np.roll(z,-1,axis=2))
    ans = np.concatenate((first,wrong),axis=2)
    if not (np.isfinite(ans)&(abs(ans)<=1.)).all():
        raise ValueError('channels')
    return ans


def signals(days,rv,names,xp,queries):
    j,one,five,count,p,o,dates = align(days,rv,names,queries)
    a = raw(rv,xp,j,one,five)
    agg = np.concatenate((np.zeros((1,17,6)),a.cumsum(axis=0)))
    personal = np.arange(17)
    finished = agg[p,personal]
    prior = finished/np.maximum(1,p[:,:,None])
    recent = (agg[count,None,:,:][:,0]-finished)/np.maximum(1,o[:,:,None])
    gap = (recent-prior)*.5
    last = np.concatenate((np.zeros((1,17,6)),a))[p,personal]
    features = np.zeros((len(queries),17,15))
    features[:,:,0] = o
    features[:,:,1] = p
    features[:,:,2] = o/17.
    features[:,:,3:12:3] = gap[:,:,:3]
    features[:,:,4:12:3] = gap[:,:,3:]
    features[:,:,5:12:3] = (last[:,:,:3]-prior[:,:,:3])*.5
    features[:,:,12:] = recent[:,:,:3]
    features[:,:,2:][o==0] = 0.
    n = count[-1]
    stats = dict(origins=n,first=len(np.unique(one[:n])),fifth=len(np.unique(five[:n])),
                 overlap=len(np.intersect1d(one[:n],five[:n])))
    return features,dates,stats


def train(names,days,features,y,v,base):
    ok = admissible(names,y,v)&(features[:,:,0]>0)
    i,j = np.where(ok)
    return days[i],v[ok],1./ok.sum(axis=1)[i],j,features[ok],y[ok]/base['XP'][ok]


def index(k):
    if k=='A':
        return 2
    i = CHANNELS.index(k[0])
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
