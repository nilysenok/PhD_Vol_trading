"""К599. Personal revisions for a fixed target and their delayed predictors."""
import numpy as np
from . import state592 as old, pair591 as p

N = 17
H = (1,5,22)
S = ('W','P','Z','D','PE','ZE','DE','A','J','K')
COLS = ((),(0,),(1,),(2,),(3,),(4,),(5,),(6,),(0,1),(0,1,2))
RULES = ('B','XP')+tuple(a+k for a in ('R','Y') for k in S)


def logmean(state,v,steps):
    l,z,ll,lz,zz = state
    w = old.PHI**steps
    return l+.5*ll+w*(z+lz)+.5*w*w*(zz-v)


def trajectory(panel,names,cut):
    days,series,train = [],[],[]
    for name in names:
        z = panel[panel.ticker.eq(name)]
        d = z.date.to_numpy('datetime64[D]')
        x = z.rv.to_numpy(float).copy()
        if np.any(d[1:]<=d[:-1]) or np.any(~np.isfinite(x)) or np.any(x<0.):
            raise ValueError('input')
        if name=='IRAO':
            x[d==old.BREAK] = np.nan
        days.append(d)
        series.append(x)
        train.append(x[:d.searchsorted(cut)])
    pars = old.fit(train)[1][:,2]
    q,v = pars[:,0:1],pars[:,1:2]
    keep = [np.flatnonzero(x>0)[:22] for x in train]
    if min(map(len,keep))<22:
        raise ValueError('prior unavailable')
    starts = np.array([a[-1]+1 for a in keep])
    n = np.array([len(x) for x in series])-starts
    path = np.zeros((n.max()+1,5,N,1))
    path[0,0,:,0] = [np.log(x[a].mean())-1./44 for x,a in zip(train,keep)]
    path[0,2] = 1./22
    path[0,4] = v
    for j in range(n.max()):
        live = np.flatnonzero(n>j)
        obs = np.array([series[i][starts[i]+j] for i in live])
        path[j+1][:,live] = old.update(path[j][:,live],q[live],v[live],obs)
    result = []
    for i,t in enumerate(names):
        hist = path[:n[i]+1,:,i,0].T
        level = hist[0]+hist[2]/2
        a = logmean(hist[:,1:],v[i,0],1)-logmean(hist[:,:-1],v[i,0],2)
        long = np.diff(level)
        revisions = np.stack((long,a-long,a),axis=1)
        revisions[~np.isfinite(series[i][starts[i]:])] = np.nan
        result.append((days[i][starts[i]:],revisions,hist,v[i,0]))
    return result


def summarize(x):
    med = np.median(x,axis=0)
    return med[0],med[1],np.median(abs(x[:,2]-med[2])),np.median(abs(x[:,2]))


def predictors(histories,axis):
    clock = np.unique(np.concatenate([h[0] for h in histories]))
    prior = np.full((len(clock),N,3),np.nan)
    for i,(d,rev,path,v) in enumerate(histories):
        prior[clock.searchsorted(d),i] = rev
    x = np.zeros((len(axis),N,16))
    masks = np.zeros((len(axis),N),dtype=int)
    xp = np.empty((len(axis),N,3))
    for i,(d,rev,path,v) in enumerate(histories):
        pos = d.searchsorted(axis)
        if pos.min()<2:
            raise ValueError('initial window')
        current = path[:,pos]
        xp[:,i,:] = np.stack([np.exp(logmean(current,v,h+1)) for h in H],axis=1)
        tilt = logmean(current,v,1)-logmean(current,v,23)
        for j,k in enumerate(pos):
            e,u = d[k-2:k]
            previous,latest = prior[clock.searchsorted([e,u])]
            good = np.isfinite(previous[:,0])&np.isfinite(latest[:,0])
            if not good[i]:
                continue
            good[i] = False
            masks[j,i] = np.sum(1<<np.flatnonzero(good))
            if good.sum()<12:
                continue
            pe,ze,de,_ = summarize(previous[good])
            pu,zu,du,amp = summarize(latest[good])
            gap = int((u-e).astype(int))
            age = int((axis[j]-u).astype(int))
            row = np.array([1.,*previous[i,:2],*latest[i,:2],tilt[j],good.sum()/16.,
                            gap,age,pu,zu,du,pe,ze,de,amp])
            x[j,i] = row/(1.+abs(row))
            x[j,i,[0,6]] = row[[0,6]]
    return x,masks,xp


def labels(histories,panel,names,axis,h):
    y,tp = p.labels(panel,axis,names,h)
    rev = np.full_like(y,np.nan)
    for i,(d,a,path,v) in enumerate(histories):
        pos = d.searchsorted(axis)
        rows = np.flatnonzero((pos<len(d))&(axis==d[np.minimum(pos,len(d)-1)]))
        k = pos[rows]
        now = logmean(path[:,k+1],v,h)
        then = logmean(path[:,k],v,h+1)
        rev[rows,i] = np.where(np.isfinite(a[k,0]),np.exp(now-then),np.nan)
    return y,tp,rev


def matured(histories,panel,names,axis,h,x,base):
    y,tp,r = labels(histories,panel,names,axis,h)
    valid = (x[:,:,0]==1.)&np.isfinite(r)&np.isfinite(y)&(y>=0)
    valid &= ~((np.array(names)=='IRAO')&(tp==old.BREAK))
    return [(x[valid[:,i],i],r[valid[:,i],i],
             y[valid[:,i],i]/base[valid[:,i],i],tp[valid[:,i],i]) for i in range(N)]


def solve(x,target):
    # Newton's method without the 1/17 factor.
    def fn(b):
        f = np.einsum('ij,j->i',x,b)
        scaled = target*np.exp(-f)
        obj = (scaled+f).sum()+11.*np.sum(b*b)
        grad = np.einsum('ij,i->j',x,1.-scaled)+22*b
        H = np.einsum('ij,ik,i->jk',x,x,scaled)+22*np.eye(len(b))
        return obj,grad,H
    b = np.zeros(x.shape[1])
    val,g,m = fn(b)
    for _ in range(60):
        norm = np.linalg.norm(g)
        if norm<1.e-11:
            break
        step = np.linalg.solve(m,g)
        for k in range(48):
            scale = .5**k
            candidate = b-scale*step
            if np.max(abs(np.einsum('ij,j->i',x,candidate)),initial=0.)>500.:
                continue
            v,a,l = fn(candidate)
            if (v<=val-1.e-4*scale*np.sum(step*g) or
                (v<=val+1.e-13*max(1.,abs(val)) and np.linalg.norm(a)<norm)):
                b,val,g,m = candidate,v,a,l
                break
        else:
            break
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm>1.e-9:
        raise ArithmeticError(norm)
    return b,norm


def estimate(archive,names,cut):
    params,record = {},[]
    for i,t in enumerate(names):
        x,r,y,tp = [np.concatenate(a) for a in zip(*(block[i] for block in archive))]
        if np.any(tp>=cut) or np.any(np.isnat(tp)):
            raise ValueError('immature')
        for s,extra in zip(S,COLS):
            idx = np.array(list(range(9))+[9+j for j in extra])
            fit = x[:,idx]
            singular = np.linalg.svd(fit,compute_uv=False)
            rank = int(np.sum(singular>singular.max(initial=0.)*1.e-10))
            for prefix,z in [('R',r),('Y',y)]:
                rule = prefix+s
                w,g = solve(fit,z) if len(z)>=22 else (np.zeros(len(idx)),np.nan)
                params[i,rule] = idx,w
                record.append(dict(ticker=t,rule=rule,n=len(z),last=str(tp.max()) if len(z) else '',
                    rank=rank,norm=g,**{f'b{j}':v for j,v in enumerate(w)}))
    return params,record


def issue(x,xp,b,params):
    forecasts = {'B':b,'XP':xp}
    for key in RULES[2:]:
        pred = xp.copy()
        for i in range(N):
            idx,w = params[i,key]
            pred[:,i] *= np.exp(np.einsum('ij,j->i',x[:,i][:,idx],w))
        if not (np.isfinite(pred)&(pred>0.)).all():
            raise ValueError('output')
        forecasts[key] = pred
    return forecasts


def gains(axis,tp,y,r,pred):
    ok = y>0.
    weights = 1./(N*ok.sum(axis=0))
    known = np.isfinite(r)&ok
    truth = y/pred['XP']
    n = pred['RW']/pred['XP']
    for k in 'PZD':
        m = pred['R'+k]/pred['XP']
        coeff = 1./n-1./m
        shift = np.log(n/m)
        full = np.where(ok,truth*coeff+shift,0.)*weights
        proxy = np.where(known,r*coeff+shift,0.)*weights
        rest = np.where(known,(truth-r)*coeff,0.)*weights
        other = np.where(ok&~known,full,0.)
        np.testing.assert_allclose(full,proxy+rest+other,atol=1.e-13,rtol=1.e-11)
        dates,indices = np.unique(tp[ok],return_inverse=True)
        s = full.sum(axis=1)
        v = np.bincount(indices,weights=full[ok])
        yield dict(signal=k,gain=full.sum(),revision=proxy.sum(),residual=rest.sum(),
                   missing=other.sum(),best_s=s.max(),best_v=v.max(),measured=known.sum())
