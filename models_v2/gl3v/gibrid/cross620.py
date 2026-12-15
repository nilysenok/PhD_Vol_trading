"""К623. Transfer from observed outcomes at two other maturities."""
import numpy as np
from .open619 import PARENTS,train,admissible,solve
from .joint614 import BREAK

CHANNELS = 'MIR'
MODELS = tuple(k+j for k in CHANNELS for j in 'RKC')
RULES = PARENTS+MODELS
H = (1,5,22)
DATES = ('j','v1','v2','prev','last','own','target')


def completed(days,rv,names):
    # Index a common completed v back to the date of the original request.
    if len(days)!=len(rv) or (days[1:]<=days[:-1]).any() or np.isinf(rv).any():
        raise ValueError('raw')
    live = np.isfinite(rv)
    ok = live.all(axis=1)&(rv>0.).all(axis=1)
    if 'IRAO' in names:
        ok &= days!=BREAK
    table = {}
    for h in H:
        prior = np.full(rv.shape,-1,int)
        for i,col in enumerate(live.T):
            idx = np.flatnonzero(col)
            prior[idx[h:],i] = idx[:-h]
        valid = ok & (prior[:,0]>=0) & (prior==prior[:,0:1]).all(axis=1)
        table[h] = np.full(len(days),-1,int)
        table[h][prior[valid,0]] = np.flatnonzero(valid)
    return table


def latest(origins,targets,queries):
    valid, = np.where((targets>=0).all(axis=1))
    v = targets[valid].max(axis=1)
    if (v<=valid).any() or (np.diff(v)<=0).any():
        raise ValueError('order')
    count = origins[v].searchsorted(queries)
    return [np.r_[-1,valid][np.maximum(0,count-k)] for k in (0,1)]


def alignment(days,table,h,queries):
    g,k = [m for m in H if m!=h]
    pair = np.column_stack((table[g],table[k]))
    j,prev = latest(days,pair,queries)
    own,_ = latest(days,table[h][:,None],queries)
    ix = np.stack([j,np.r_[table[g],-1][j],np.r_[table[k],-1][j],prev,
                   np.r_[table[k],-1][prev],own,np.r_[table[h],-1][own]],axis=1)
    dates = np.append(days,np.datetime64('NaT','D'))[ix]
    if (dates>=queries[:,None]).any():
        raise ValueError('unmatured')
    return ix,dates


def contributions(z,b):
    if not (z>0.).all():
        raise ValueError('label')
    mz,mb = [x.mean(axis=1,keepdims=True) for x in (z,b)]
    common = np.broadcast_to((mz-1.)*mb,z.shape)
    cross = (z-mz)*(b-mb)
    np.testing.assert_allclose((common+cross).mean(axis=1),((z-1.)*b).mean(axis=1),
                               rtol=1.e-11,atol=1.e-11)
    return np.stack((common,cross,cross/mz),axis=2)


def signals(days,rv,names,history,h,queries):
    table = completed(days,rv,names)
    ix,dates = alignment(days,table,h,queries)
    def value(g,j):
        use = j>=0
        out = np.zeros((len(j),len(names),3))
        if use.any():
            a = j[use]
            f = history[g]
            b = np.log(f['T'][a]/f['XP'][a])
            out[use] = contributions(rv[table[g][a]]/f['P'][a],b)
        return out
    def donor(j):
        a,b = [value(m,j) for m in H if m!=h]
        return (a+b)*.5
    main = donor(ix[:,0])
    own = value(h,ix[:,5])
    control = np.roll(main,-1,axis=1)
    control[:,:,0] = donor(ix[:,3])[:,:,0]
    x = np.stack([main,own,control],axis=3).reshape(len(queries),len(names),9)
    if not np.isfinite(x).all():
        raise ValueError('signal')
    return x,dates


def design(features,base):
    raw = features*np.log(base['T']/base['XP'])[:,:,None]
    return raw/(1.+abs(raw))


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
