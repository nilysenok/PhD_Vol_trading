"""К595. One-sided assumed density filter. Only development prefixes."""
import numpy as np
from scipy.optimize import nnls
from scipy.special import roots_hermitenorm, wrightomega

LAGS = np.array([1,5,22,44])
PHI = np.exp(-.2)
DESIGN = np.stack((LAGS,2*(1-PHI**LAGS),np.full(4,2)),axis=1)
RULES = ('S',)+tuple(k+j for k in 'LZX' for j in 'GIP')
R,W = roots_hermitenorm(21)
LW = np.log(W)
BREAK = np.datetime64('2015-01-20')


def variogram(x):
    valid = (x>0)&np.isfinite(x)
    y = np.log(np.where(valid,x,1.))
    c = np.r_[0,np.cumsum(~valid)]
    res = []
    for k in LAGS:
        loc = np.flatnonzero(c[k+1:]==c[:-k-1])
        m = 0
        nxt = 0
        for j in loc:
            if j>=nxt:
                m += 1
                nxt = j+k+1
        d = y[loc+k]-y[loc]
        res.append((len(d),m,d.var() if len(d)>1 else np.nan))
    return np.array(res)


def fit(series):
    stats = np.stack([variogram(x) for x in series])
    active = stats[:,:,0].min(axis=1)>=2
    param = np.zeros((len(series),3))
    for j in np.flatnonzero(active):
        param[j] = nnls(DESIGN,stats[j,:,2])[0]
    group = param[active].mean(axis=0) if active.any() else np.zeros(3)
    personal = param.copy()
    personal[~active] = group
    m = stats[:,-1,1]*active
    rate = m/(m+6.)
    pooled = []
    for i in range(len(series)):
        sel = active&(np.arange(len(series))!=i)
        other = param[sel].mean(axis=0) if sel.any() else group
        pooled.append(rate[i]*personal[i]+(1.-rate[i])*other)
    pars = np.stack((np.broadcast_to(group,param.shape),personal,np.array(pooled)),axis=1)
    q = np.zeros((len(series),len(RULES)))
    v = np.zeros_like(q)
    q[:,1:4] = q[:,7:] = pars[:,:,0]
    v[:,4:7] = v[:,7:] = pars[:,:,1]
    return stats,pars,rate,q,v


def posterior(a,V,y):
    # Missing measurement returns the prior, zero is an exact exponential tilt.
    b,C = a.copy(),V.copy()
    b[y==0] -= V[y==0]
    mask = (V>0)&(y>0)
    if mask.any():
        mu,t,u = a[mask],V[mask],y[mask]
        w = wrightomega(np.log(t)+np.log(u)+t-mu)
        center = mu-t+w
        d = np.sqrt(t/(1+w))[:,None]*R
        logp = LW+(w/t)[:,None]*(.5*d*d-d-np.expm1(-d))
        p = np.exp(logp-logp.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        adj = (d*p).sum(axis=1)
        b[mask] = center+adj
        C[mask] = ((d-adj[:,None])**2*p).sum(axis=1)
    return b,C


def update(state,q,v,obs):
    l,z,ll,lz,zz = state
    l = l-.5*q
    z = PHI*z
    ll = ll+q
    lz = PHI*lz
    zz = PHI**2*zz+(1.-PHI**2)*v
    a = l+z-v*.5
    V = ll+2*lz+zz
    if np.any(V<0):
        raise ValueError('variance')
    b,C = posterior(a,V,np.broadcast_to(obs[:,None],a.shape))
    den = np.where(V==0,1.,V)
    k,j = (ll+lz)/den,(zz+lz)/den
    dl,dv = b-a,C-V
    ans = np.array([l+k*dl,z+j*dl,ll+k*k*dv,lz+k*j*dv,zz+j*j*dv])
    _,_,x,y,r = ans
    if not np.isfinite(ans).all() or np.any(x+r-np.hypot(x-r,2*y)<-2.e-12):
        raise ArithmeticError('state')
    return ans


def forecast(state,v,h):
    if h not in (1,5,22):
        raise ValueError(h)
    l,z,ll,lz,zz = state
    p = PHI**(h+1)
    f = np.exp(l+.5*ll+p*(z+lz)+.5*p*p*(zz-v))
    if not (np.isfinite(f)&(f>0)).all():
        raise ArithmeticError('mean')
    return f


def filter_block(panel,names,cut,dates):
    if dates.min()<cut:
        raise ValueError('boundary')
    values,prior,indices = [],[],[]
    for name in names:
        z = panel.loc[panel.ticker.eq(name)]
        days = z.date.to_numpy('datetime64[D]')
        if np.any(days[1:]<=days[:-1]):
            raise ValueError('order')
        stop = days.searchsorted(dates)
        vals = z.rv.to_numpy(float)[:stop.max()].copy()
        if np.any(vals<0) or not np.isfinite(vals).all():
            raise ValueError('observation')
        if name=='IRAO':
            vals[days[:len(vals)]==BREAK] = np.nan
        prior.append(vals[:days.searchsorted(cut)])
        values.append(vals)
        indices.append(stop)
    stats,pars,rate,q,v = fit(prior)
    starts = np.zeros(len(names),int)
    initial = np.ones(len(names))
    for i,x in enumerate(prior):
        valid = np.flatnonzero(x>0)[:22]
        if len(valid)==22:
            starts[i] = valid[-1]+1
            initial[i] = x[valid].mean()
    ready = starts>0
    count = np.where(ready,np.array(indices).T-starts,0)
    if count.min()<0:
        raise ValueError('cold start')
    n = count.max()
    y = np.full((n,len(names)),np.nan)
    for i in np.flatnonzero(ready):
        y[:count[-1,i],i] = values[i][starts[i]:]
    history = np.zeros((n+1,5,*q.shape))
    history[0,0] = np.log(initial[:,None])-1./44
    history[0,2] = 1./22
    history[0,4] = v
    for j in range(n):
        live = count[-1]>j
        history[j+1][:,live] = update(history[j][:,live],q[live],v[live],y[j,live])
    issued = history[count,:,np.arange(len(names)),:].transpose(2,0,1,3)
    return issued,v,ready,(stats,pars,rate,starts)


def predict(output,base,h):
    state,v,ready,_ = output
    values = forecast(state,v,h)
    values[:,~ready,:] = base[:,~ready,None]
    return {'B':base,**{rule:values[:,:,j] for j,rule in enumerate(RULES)}}
