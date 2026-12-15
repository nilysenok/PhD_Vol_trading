"""К645. Renewal of market breadth on each recipient's session clock."""
import numpy as np
from .queue636 import PARENTS,admissible,panel_data
from .queue640 import split as decompose

CHANNELS = 'FPR'
MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]
U,Z = 23,24


def split(y,pred):
    aliases = dict(XP=pred['XP'])
    for k,j in zip(CHANNELS,'HAD'):
        aliases[j+'R'] = pred[k+'R']
    for k,row in zip(CHANNELS,decompose(y,aliases)):
        yield dict(row,signal=k+'R')


def measure(raw):
    a,b = raw[:,:,:50:2],raw[:,:,1:50:2]
    ok = np.isfinite(a)&np.isfinite(b)
    def others(m):
        return m.sum(axis=1,keepdims=True)-m
    n = others(ok)
    good = n>=8
    groups = []
    for sign in [1,(-1)**np.arange(17)[None,:,None]]:
        u,v = [others(np.where(ok,np.sign(x)*sign,0).astype(np.int64)) for x in (a,b)]
        both = good&(u*u>=2*n)&(v*v>=2*n)
        groups.extend((good&(u*u>=4*n)&(v*v<n),both&(u*v>0),both&(u*v<0)))
    features = np.zeros((*raw.shape[:2],14))
    features[:,:,0] = good.sum(axis=2)
    features[:,:,1] = 1
    features[:,:,2:8] = np.stack([f.sum(axis=2) for f in groups],axis=2)
    return features


def transition(coarse=False):
    a = np.arange(25)
    return np.stack((np.ones_like(a) if coarse else np.where(a>=U,Z,np.minimum(22,a+1)),
                     np.zeros_like(a),np.full_like(a,U)),axis=1)


def labels(features):
    return np.where(features[...,0:1]==0,2,(features[...,2:8]>0).astype(int))


def clocks(dates,raw,observed):
    if (dates[1:]<=dates[:-1]).any() or raw.shape!=(len(dates),17,51):
        raise ValueError('grid')
    trans = transition()
    values = measure(raw)
    result = []
    for i in range(17):
        take = observed[:,i]
        x = values[take,i]
        events = labels(x)
        state = np.full(6,Z)
        for row,j in zip(x,events):
            state = trans[state,j]
            row[8:] = state
        result.append((dates[take],x))
    return result


def signals(clock,days):
    values = np.zeros((len(days),17,14))
    values[:,:,8:] = Z
    stamp = np.full((len(days),17),np.datetime64('NaT','D'))
    for i,(d,x) in enumerate(clock):
        idx = d.searchsorted(days)-1
        take = idx>=0
        stamp[take,i] = d[idx[take]]
        values[take,i] = x[idx[take]]
    if np.any(stamp>=days[:,None]):
        raise ValueError('time')
    return values,stamp


def outcomes(clock,days,v,h):
    result = np.full((*v.shape,6),-1)
    for i,(d,x) in enumerate(clock):
        ok = ~np.isnat(v[:,i])
        ix = d.searchsorted(days[ok])
        if not (np.array_equal(d[ix],days[ok]) and np.array_equal(d[ix+h],v[ok,i])):
            raise ValueError('horizon')
        result[ok,i] = labels(x[ix+h])
    return result


def collapse(a):
    return np.where((a==0)|(a==U),a,1)


def counts(clock,j,step=1,coarse=False):
    n = np.zeros((17,25,3))
    for i,(_,x) in enumerate(clock):
        start = x[:-step,8+j].astype(int)
        end = labels(x[step:])[:,j]
        np.add.at(n[i],(collapse(start) if coarse else start,end),1)
    return n


def smooth(n,pi):
    rest = (n.sum(axis=0)-n)/16.
    q = (rest+22*pi[:,None,:])/(rest.sum(axis=2,keepdims=True)+22.)
    return (n+22*q)/(n.sum(axis=2,keepdims=True)+22.)


def renew(t,h,coarse=False):
    d = np.zeros((17,25,25))
    for a,cols in enumerate(transition(coarse)):
        for j,c in enumerate(cols):
            d[:,a,c] += t[:,a,j]
    x = t
    for _ in range(h):
        x = np.einsum('ijk,ikl->ijl',d,x)
    return x


def laws(clock,j,h):
    n = counts(clock,j)
    pi = (n.sum(axis=1)+1.)/(n.sum(axis=(1,2))[:,None]+3.)
    main = renew(smooth(n,pi),h)
    direct = smooth(counts(clock,j,h+1),pi)
    coarse = renew(smooth(counts(clock,j,coarse=True),pi),h,True)[:,collapse(np.arange(25))]
    null = main.copy()
    null[:,:,:2] = ((1.-main[:,:,2:])*pi[:,None,:2]/pi[:,None,:2].sum(axis=2,keepdims=True))
    for m in (main,direct,coarse,null):
        if not np.isfinite(m).all() or m.min() < -1.e-12 or abs(m.sum(axis=2)-1).max()>1.e-12:
            raise ArithmeticError('state law')
    return pi,dict(R=main,L=main,E=direct,G=coarse,U=null,C=main)


def train(names,days,y,v,classes,xp):
    ok = admissible(names,y,v)
    i,j = np.where(ok)
    return days[i],v[ok],j,classes[ok],y[ok]/xp[ok]


def history(samples,cut):
    if not samples:
        return 0,'',np.empty(0,int),np.empty((0,6),int),np.empty(0)
    s,v,i,j,r = [np.concatenate(a) for a in zip(*samples)]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any() or (j<0).any():
        raise ValueError('maturity')
    return len(np.unique(s)),str(v.max()) if len(v) else '',i,j,r


def intensity(ids,j,r):
    n,d = np.zeros((2,17,3))
    np.add.at(n,(ids,j),1.)
    np.add.at(d,(ids,j),r)
    peer = ((d.sum(axis=0)-d)/16.+22.)/((n.sum(axis=0)-n)/16.+22.)
    return n,(d+22.*peer)/(n+22.),peer


def apply(clock,archive,cut,x,base,h):
    if any((d>=cut).any() for d,_ in clock):
        raise ValueError('clock cutoff')
    days,last,ids,events,r = history(archive,cut)
    predictions,prob,stats = dict(base),{},[]
    for idx,channel in enumerate(CHANNELS):
        for j,modes in [(idx,'REGUC'),(idx+3,'L')]:
            pi,dist = laws(clock,j,h)
            n,individual,peer = intensity(ids,events[:,j],r)
            valid = (days>=22)&(n.sum(axis=1)>0)
            for mode in modes:
                key = channel+mode
                mu = peer if mode=='C' else individual
                p = dist[mode][np.arange(17),x[:,:,8+j].astype(int)]
                prob[key] = (j,p,pi)
                denom = (pi*mu).sum(axis=1)
                multiplier = (p*mu).sum(axis=2)/denom
                predictions[key] = base['XP']*np.where(valid,multiplier,1.)
                for i in range(17):
                    stats.append(dict(rule=key,index=i,days=days,last=last,
                        n0=int(n[i,0]),n1=int(n[i,1]),nu=int(n[i,2]),
                        mu0=mu[i,0],mu1=mu[i,1],muu=mu[i,2],
                        pi0=pi[i,0],pi1=pi[i,1],piu=pi[i,2],
                        lo=p[:,i,1].min(),hi=p[:,i,1].max()))
    if any(not (np.isfinite(z)&(z>0.)).all() for z in predictions.values()):
        raise ArithmeticError('prediction')
    return {k:predictions[k] for k in RULES},prob,stats


def diagnostic(classes,y,j,p,pi):
    ok = y>0.
    def avg(a):
        return (np.where(ok,a,0.).sum(axis=0)/ok.sum(axis=0)).mean()
    event = classes[:,:,j]==1
    absent = classes[:,:,j]==2
    raised = ok&(p[:,:,1]>pi[:,1]+1.e-10)
    return dict(brier=avg((p[:,:,1]-event)**2),static=avg((pi[:,1]-event)**2),
                brier_u=avg((p[:,:,2]-absent)**2),static_u=avg((pi[:,2]-absent)**2),
                raised=int(raised.sum()),wrong=int((raised&~event).sum()),
                actual=avg(event),expected=avg(p[:,:,1]))
