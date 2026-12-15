"""К616. Updates of one position, conditional on total repricing."""
import numpy as np
from .strip608 import ref,c,p,BREAK
from .share611 import center
from .trust609 import past,solve
from .revisions596 import logmean

CHANNELS = 'NPR'
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RFLCUG')
WIDTH = 14


def calendar(sub,names,dates,cut):
    z = sub.pivot(index='date',columns='ticker',values='rv')[names]
    days = z.index.to_numpy('datetime64[D]')
    y = z.to_numpy(float)
    if np.min((y[days<np.datetime64('2014-10-01')]>0.).sum(axis=0))<22:
        raise ValueError('initial window')
    valid = (days>=cut)&((days!=BREAK)|('IRAO' not in names))&np.isfinite(y).all(axis=1)&(y>0).all(axis=1)
    pos = days.searchsorted(dates)
    ok = pos>=6
    loc = np.flatnonzero(ok)
    ok[loc] &= valid[pos[loc,None]+np.arange(-6,0)].all(axis=1)
    return ok


def shape(x):
    length = abs(x).sum(axis=1)
    ratio = np.divide(x.sum(axis=1),length,out=np.zeros_like(length),where=length>1.e-12)
    path = np.cumsum(x,axis=1)
    dist = abs(path)
    j = np.argmax(dist.max(axis=1,keepdims=True)-dist<=1.e-12,axis=1)
    peak = np.take_along_axis(path,j[:,None,:],axis=1)[:,0,:]
    return x[:,-1],ratio,peak-path[:,-1]


def window(sub,names,dates,cut,path):
    state = np.zeros((len(dates),17,WIDTH))
    edges = np.full((len(dates),2),np.datetime64('NaT','D'))
    active = np.ones(len(dates),bool)
    ll = np.zeros((len(dates),6,17))
    alt = np.zeros((len(dates),5,17))
    tilt = np.zeros((len(dates),17))
    known = np.zeros_like(tilt)
    for i,(axis,_,u,v) in enumerate(path):
        pos = axis.searchsorted(dates)
        good = pos>=6
        ix = np.maximum(0,pos[:,None]+np.arange(-6,0))
        keys = axis[ix]
        y = sub.loc[sub.ticker.eq(names[i]),'rv'].to_numpy(float)[-len(axis):]
        good &= (keys[:,0]>=cut)&(y[ix]>0).all(axis=1)
        if names[i]=='IRAO':
            good &= (keys!=BREAK).all(axis=1)
        if i==0:
            seq = keys
        active &= good&(keys==seq).all(axis=1)
        if good.any():
            for j in range(6):
                a = u[:,ix[good,j]+1]
                ll[good,j,i] = logmean(a,v,6-j)
                if j:
                    old = u[:,ix[good,j]]
                    alt[good,j-1,i] = logmean(a,v,1)-logmean(old,v,2)
            tilt[good,i] = ll[good,5,i]-logmean(u[:,pos[good]],v,23)
            known[good,i] = np.log(y[ix[good,5]])-logmean(u[:,pos[good]-1],v,1)
    np.testing.assert_array_equal(active,calendar(sub,names,dates,cut))
    if active.any():
        state[active,:,0] = 1.
        edges[active] = seq[active][:,[0,5]]
        x = np.diff(ll[active],axis=1)
        np.testing.assert_allclose(x.sum(axis=1),ll[active,-1]-ll[active,0],atol=1.e-13)
        np.testing.assert_array_equal(x[:,-1],alt[active,-1])
        for j,y in enumerate((tilt[active],known[active],x.sum(axis=1))):
            state[active,:,j+2] = center(c(y))
        k = shape(x)
        alt_k = (x[:,0],)+shape(alt[active])[1:]
        for j in range(3):
            state[active,:,5+3*j:8+3*j] = np.stack(
                [center(c(t)) for t in (k[j],abs(k[j]),alt_k[j])],axis=2)
    if (edges[:,1]>=dates).any() or not np.isfinite(state).all():
        raise ValueError('window')
    return state,edges


def features(state,xp):
    x = state.copy()
    x[:,:,1] = center(c(np.log(xp/xp.mean(axis=1,keepdims=True))))*x[:,:,0]
    return x


def expand(x):
    return np.concatenate((x,np.roll(x[:,:,[5,8,11]],-1,axis=1)),axis=2)


def columns(x,rule):
    channel,method = rule
    j = CHANNELS.index(channel)
    w = x[:,1:5]
    if method=='L':
        return w
    k = 5+3*j
    z = np.column_stack((w,x[:,k+1]))
    if method=='F':
        return z
    v = x[:,{'C':14+j,'U':k+2}.get(method,k)]
    if method=='G':
        return np.column_stack((w[:,:3],x[:,k+1],v))
    return np.column_stack((z,v))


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
    counts,checks = [],[]
    for rule,(ok,coef) in params.items():
        data = columns(x.reshape(-1,17),rule)
        f = xp*np.exp(np.einsum('ij,j->i',data,coef).reshape(xp.shape))
        if not (np.isfinite(f)&(f>0.)).all():
            raise ValueError('forecast')
        z[rule] = f
        deviation = abs(np.log(f/xp).sum(axis=1)).max()
        if deviation>1.e-10:
            raise ArithmeticError('centering')
        checks.append(dict(rule=rule,deviation=deviation))
        for i,t in enumerate(names):
            changed = np.sum(abs(f[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(ticker=t,rule=rule,active=np.sum(x[:,i,0]>0.) if ok else 0,
                               different=changed))
    return z,counts,checks
