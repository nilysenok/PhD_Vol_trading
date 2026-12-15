"""К613. Daily features from common mature dates. Rows ordered by v."""
import numpy as np
from .strip608 import ref,c,p,BREAK
from .trust609 import solve,past

CHANNELS = 'PDH'
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RAFCUL')
TIME = np.arange(22)-10.5
STEP = (TIME>0).astype(float)-.5
STEP -= (STEP@TIME)/(TIME@TIME)*TIME
STEP /= np.linalg.norm(STEP)
PERM = (np.arange(11)[:,None]+[0,11]).ravel()


def energy(u):
    v = np.sum((u-u.mean(axis=1,keepdims=True))**2,axis=1)/21.
    a = v-.5*np.mean((u[:,1::2]-u[:,::2])**2,axis=1)
    return np.sqrt(v),a


def norm(x,y):
    return np.divide(x,y,out=np.zeros_like(x),where=y>1.e-12)


def signals(e):
    m = (e.sum(axis=2,keepdims=True)-e)/16.
    se,ae = energy(e)
    sm,am = energy(m)
    sr,ar = energy(e-m)
    v = e-e.mean(axis=1,keepdims=True)
    b = norm((v*STEP[None,:,None]).sum(axis=1),se)
    z = np.divide(ae-ar-am,2.*sr*sm,out=np.zeros_like(sr),where=(sr>1.e-12)&(sm>1.e-12))
    return (c(v[:,-1]),c(norm(norm(ae,se),se)),
            c(b),c(np.where(se>1.e-12,b*b-1.,0.)),
            c(m[:,-1]-m.mean(axis=1)),c(z))


def window(e):
    d,k,b,l,w,q = signals(e)
    _,j,_,r,_,t = signals(e[:,PERM])
    mean = e.mean(axis=1)
    return np.stack((np.ones_like(d),c(mean),c(energy(e)[0]),
                    c((mean.sum(axis=1,keepdims=True)-mean)/16.),d,k,j,b,l,r,w,q,t),axis=2)


def records(sub,dates,names,h,xp,block):
    y,tp = p.labels(sub,dates,names,h)
    good = np.isfinite(y)&(y>0)&~np.isnat(tp)
    good &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    rows,cols = np.where(good)
    days,ix = np.unique(tp[good],return_inverse=True)
    e = np.full((len(days),17),np.nan)
    e[ix,cols] = np.log(y[good]/xp[good])
    if np.isfinite(e).sum()!=len(rows):
        raise ValueError('duplicate label')
    ok = np.isfinite(e).all(axis=1)
    return days[ok],e[ok],np.full(ok.sum(),block)


def features(history,dates):
    v,e,blocks = [np.concatenate(a) for a in zip(*history)]
    if np.isnat(v).any() or (v[1:]<=v[:-1]).any():
        raise ValueError('order')
    stop = v.searchsorted(dates,side='left')
    ok = stop>=22
    pos = stop[ok,None]+np.arange(-22,0)
    x = np.zeros((len(dates),17,13))
    edges = np.full((len(dates),2),np.datetime64('NaT','D'))
    spans = np.zeros(len(dates),int)
    if ok.any():
        x[ok] = window(e[pos])
        edges[ok] = v[pos[:,[0,-1]]]
        spans[ok] = 1+np.sum(np.diff(blocks[pos],axis=1)!=0,axis=1)
    if (edges[:,1]>=dates).any() or not np.isfinite(x).all():
        raise ValueError('profile')
    return x,edges,spans


def columns(x,rule):
    channel,method = rule
    base = x[:,1:4]
    if method=='L':
        return base
    j = CHANNELS.index(channel)
    d = x[:,4+j*3]
    if method=='F':
        return np.column_stack((base,d))
    k = x[:,5+j*3]
    if method=='A':
        return np.column_stack((base,d,k))
    if method=='C':
        k = x[:,13+j]
    if method=='U':
        k = x[:,6+j*3]
    return np.column_stack((base,d,k,d*k))


def expand(x):
    return np.concatenate((x,np.roll(x[:,:,[5,8,11]],-1,axis=1)),axis=2)


def estimate(archive,names,cut):
    _,s,v,r,x = [np.concatenate(a) for a in zip(*archive)]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any():
        raise ValueError('immature')
    ok = x[:,0]>0.
    days,ix,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    wt = 1./count[ix]
    np.testing.assert_allclose(np.bincount(ix,weights=wt),np.ones(len(days)))
    params,rows = {},[]
    for rule in RULES[2:]:
        data = columns(x[ok],rule)
        if len(days)>=22:
            coef,grad = solve(data,r[ok],wt)
        else:
            coef,grad = np.zeros(data.shape[1]),0.
        sig = np.linalg.svd(data,compute_uv=False)
        rank = (sig>1.e-10*sig[0]).sum() if len(sig) else 0
        params[rule] = len(days)>=22,coef
        rows.append(dict(rule=rule,n=ok.sum(),dates=len(days),last=str(v[ok].max()) if ok.any() else '',
                    rank=rank,grad=grad,**dict(zip(('b0','b1','b2','b3','b4','b5'),np.pad(coef,(0,6-len(coef)))))))
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    for rule,(ok,coef) in params.items():
        data = columns(x.reshape(-1,16),rule)
        f = xp*np.exp(np.einsum('ij,j->i',data,coef).reshape(xp.shape))
        if not (np.isfinite(f)&(f>0.)).all():
            raise ValueError('forecast')
        z[rule] = f
        for i,t in enumerate(names):
            changed = np.sum(abs(f[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(ticker=t,rule=rule,active=np.sum(x[:,i,0]>0.) if ok else 0,
                               different=changed))
    return z,counts
