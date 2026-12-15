"""К597. Recover overlap moments from observed intervals. No evaluation years."""
import numpy as np
from scipy.optimize import nnls,brentq
from scipy.special import polygamma
from . import state592 as prior

LAGS = prior.LAGS
PHI = prior.PHI
RULES = ('XP','A','F','AQ','G','GG','GN','C','CM','CU','CN')
HYP = dict(A=('F','AQ'),G=('GG','GN'),C=('CM','CU','CN'))
CROSS = RULES[7:]


def channels(t,prices):
    if not (np.isfinite(prices)&(prices>0.)).all() or np.any(t[1:]<=t[:-1]):
        raise ValueError('bad input')
    starts = np.r_[0,np.flatnonzero(np.diff(t)!=np.timedelta64(10,'m'))+1,len(t)]
    j = np.diff(starts).argmax()
    blocks = (starts[j+1]-starts[j])//8
    if not blocks:
        return np.nan,np.nan
    w = prices[starts[j]:starts[j]+blocks*8].reshape(-1,8)
    d = np.log(w[:,1::2]/w[:,::2])**2
    a,b = d[:,[0,3]].mean(),d[:,[1,2]].mean()
    return (np.log(a),np.log(b)) if min(a,b)>0 else (np.nan,np.nan)


def grid(t,prices):
    dates,idx = np.unique(t.astype('datetime64[D]'),return_index=True)
    return dates,np.array([channels(t[a:b],prices[a:b]) for a,b in
                           zip(idx,np.r_[idx[1:],len(t)])])


def trace_row(pos,k):
    n = len(pos)
    if n<2:
        return np.zeros(3)
    seq = np.bincount(pos-pos[0])
    pairs = np.correlate(seq,seq,'full')[len(seq)-1:].copy()
    pairs[1:] *= 2
    assert pairs.sum()==n*n
    d = np.arange(len(seq))
    values = np.array([np.maximum(k-d,0),2*PHI**d-PHI**abs(k-d)-PHI**(k+d),
                       2*(d==0)-(d==k)])
    return values[:,0]-np.sum(values*pairs,axis=1)/(n*n)


def moments(y,ab=None):
    if ab is not None and ab.shape!=(len(y),2):
        raise ValueError('channels')
    valid = np.isfinite(y)&(y>0)
    if ab is not None:
        valid &= np.isfinite(ab).all(axis=1)
    x = np.log(np.where(valid,y,1.))
    c = np.r_[0,np.cumsum(~valid)]
    rows = []
    for k in LAGS:
        pos = np.flatnonzero(c[k+1:]==c[:-k-1])
        m,stop = 0,0
        for j in pos:
            if j>=stop:
                m += 1
                stop = j+k+1
        n = len(pos)
        diff = x[pos+k]-x[pos]
        a,b,e = trace_row(pos,k)
        row = dict(k=k,n=n,m=m,Q=a,Z=b,E=e,D=diff.var() if n>=2 else np.nan)
        if ab is not None:
            u=w=own=cov=ratio=np.nan
            if n>=2:
                left,right = (ab[pos+k]-ab[pos]).T
                u = ((left+right)*.5).var()
                w = ((left-right)*.5).var()
                own = (left.var()+right.var())*.5
                cov = ((left-left.mean())*(right-right.mean())).mean()
                np.testing.assert_allclose(cov,u-w,atol=1.e-12,rtol=1.e-12)
                ratio = w/e
            row.update(U=u,W=w,CN=own,C=u-w,cov=cov,ratio=ratio)
        rows.append(row)
    design = np.array([[r[k] for k in 'QZE'] for r in rows])
    return rows,design


def rank(x):
    s = np.linalg.svd(x,compute_uv=False)
    return int(np.sum(s>1.e-10*s[0]))


def estimate(y,ab):
    info,design = moments(y)
    grid_info,grid_design = moments(y,ab)
    n = np.array([r['n'] for r in info])
    simple = prior.DESIGN*((n-1.)/np.maximum(n,1.))[:,None]
    outputs = {}
    detail = {}
    for key,mat in (('A',design),('F',simple)):
        detail[key] = rank(mat)
        if n.min()>=2 and detail[key]==3:
            outputs[key] = nnls(mat,np.array([r['D'] for r in info]))[0]
    detail.update(C=rank(grid_design[:,:2]),CM=rank(grid_design))
    if (min(r['n'] for r in grid_info)>=2 and detail['C']==2 and detail['CM']==3):
        for key,column in zip(CROSS,('C','D','U','CN')):
            dims = 2 if key in ('C','CU') else 3
            fit = nnls(grid_design[:,:dims],np.array([r[column] for r in grid_info]))[0]
            outputs[key] = np.pad(fit,(0,3-dims))
    return outputs,detail,info,grid_info


def shape(e):
    if e<=0 or not np.isfinite(e):
        raise ValueError('precision')
    def fn(x):
        return polygamma(1,x)-e
    alpha = brentq(fn,.5/np.sqrt(e),1.+2./e,xtol=1.e-15,rtol=1.e-14)
    if abs(fn(alpha))>1.e-11*(1.+e):
        raise ArithmeticError('trigamma')
    return alpha,float(fn(alpha))


def pool(personal,good,m,backup):
    ans = backup.copy()
    for i in np.flatnonzero(good):
        other = good.copy()
        other[i] = False
        lam = m[i]/(m[i]+6.)
        center = personal[other].mean(axis=0) if other.any() else personal[i]
        ans[i] = lam*personal[i]+(1.-lam)*center
    return ans


def fit(history,proxy):
    stats,pars,rate,_,_ = prior.fit(history)
    individual = pars[:,1]
    xp = pars[:,2]
    active = stats[:,:,0].min(axis=1)>=2
    est = [estimate(y,ab) for y,ab in zip(history,proxy)]
    m = stats[:,-1,1]*active
    mg = np.array([r[3][-1]['m'] for r in est])
    learned = {}
    records = []
    raw = {}
    for rule in ('A','F',*CROSS):
        valid = np.array([rule in r[0] for r in est])
        own = np.array([r[0].get(rule,individual[i]) for i,r in enumerate(est)])
        is_cross = rule in CROSS
        learned[rule] = pool(own,valid if is_cross else active,mg if is_cross else m,xp)
        raw[rule] = own,valid
    q,v = np.broadcast_to(xp[:,:2].T[:,:,None],(2,len(xp),len(RULES))).copy()
    for rule,coeff in learned.items():
        j = RULES.index(rule)
        q[:,j],v[:,j] = coeff[:,:2].T
    v[:,3] = v[:,1]
    noise = (m[:,None]*pars[:,[1,0],2]+np.pi**2/6)/(m[:,None]+1)
    alpha = np.ones_like(q)
    for i in range(len(xp)):
        record = dict(m=m[i],mg=mg[i],**{f'rank{k}':a for k,a in est[i][1].items()})
        for j,k in enumerate(('G','GG')):
            alpha[i,4+j],err = shape(noise[i,j])
            record.update({f'e{k}':noise[i,j],f'alpha{k}':alpha[i,4+j],f'err{k}':err})
        for j,rule in enumerate(RULES):
            record.update({f'q{rule}':q[i,j],f'v{rule}':v[i,j]})
            if rule in raw:
                personal,ok = raw[rule]
                record['used'+rule] = int(ok[i])
                for key,val in zip('qve',personal[i]):
                    record[key+'I'+rule] = val
        records.append(record)
    return (q,v,alpha,noise[:,0]),records,est


BREAK,R,LW,wrightomega = prior.BREAK,prior.R,prior.LW,prior.wrightomega


def posterior(a,V,y,alpha,e):
    # Missing measurement returns the prior, zero is an exact exponential tilt.
    b,C = a.copy(),V.copy()
    gauss = np.zeros_like(y,dtype=bool)
    gauss[:,6] = True
    zero = (y==0)&~gauss
    b[zero] -= V[zero]*alpha[zero]
    mask = (V>0)&(y>0)&~gauss
    if mask.any():
        mu,t,u = a[mask],V[mask],y[mask]
        w = wrightomega(np.log(t)+np.log(alpha[mask])+np.log(u)+alpha[mask]*t-mu)
        center = mu-alpha[mask]*t+w
        d = np.sqrt(t/(1+w))[:,None]*R
        logp = LW+(w/t)[:,None]*(.5*d*d-d-np.expm1(-d))
        p = np.exp(logp-logp.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        adj = (d*p).sum(axis=1)
        b[mask] = center+adj
        C[mask] = ((d-adj[:,None])**2*p).sum(axis=1)
    m = (y[:,6]>0)&(V[:,6]>0)
    var = V[m,6]
    gain = var/(var+e[m])
    b[m,6] += gain*(np.log(y[m,6])+.5*e[m]-a[m,6])
    C[m,6] = gain*e[m]
    return b,C


def update(state,q,v,alpha,e,obs):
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
    b,C = posterior(a,V,np.broadcast_to(obs[:,None],a.shape),alpha,e)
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


def filter_block(panel,names,cut,dates,proxies):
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
    (q,v,alpha,e),records,est = fit(prior,[proxies[t][:len(x)] for t,x in zip(names,prior)])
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
        history[j+1][:,live] = update(history[j][:,live],q[live],v[live],alpha[live],e[live],y[j,live])
    issued = history[count,:,np.arange(len(names)),:].transpose(2,0,1,3)
    return issued,v,ready,(records,est,starts)


def predict(output,base,h):
    state,v,ready,_ = output
    values = forecast(state,v,h)
    values[:,~ready,:] = base[:,~ready,None]
    return {'B':base,**{rule:values[:,:,j] for j,rule in enumerate(RULES)}}
