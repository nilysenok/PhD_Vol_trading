"""К617. Joint convex continuation criterion with delayed direct outcomes."""
import numpy as np
from .strip608 import ref,c,p,BREAK
from .share611 import center
from .trust609 import past,solve
from .revisions596 import logmean

CHANNELS = 'JMI'
RULES = ('B','XP','Y')+tuple(s+t for s in CHANNELS for t in 'RFUOZ')


def calendar(sub,names,dates,cut):
    z = sub.pivot(index='date',columns='ticker',values='rv')[names]
    days = z.index.to_numpy('datetime64[D]')
    y = z.to_numpy(float)
    if np.min((y[days<np.datetime64('2014-10-01')]>0.).sum(axis=0))<22:
        raise ValueError('initial window')
    valid = (days>=cut)&((days!=BREAK)|('IRAO' not in names))&np.isfinite(y).all(axis=1)&(y>0).all(axis=1)
    pos = days.searchsorted(dates)
    ready = (pos>0)&valid[np.maximum(0,pos-1)]
    j = np.minimum(pos,len(days)-1)
    return ready,ready&valid[j]&(days[j]==dates)


def design(level,a,b,far):
    shared = [z.mean(axis=1,keepdims=True) for z in (a,b,level,far)]
    common = [np.broadcast_to(z,level.shape) for z in (shared[0],shared[1],shared[2]-shared[3])]
    out = np.stack((center(level),center(a),center(b),*common),axis=2)
    return c(out)


def snapshot(sub,names,path,dates,k):
    log,a,b,far = np.zeros((4,len(dates),17))
    for i,(axis,_,u,v) in enumerate(path):
        pos = axis.searchsorted(dates)
        np.testing.assert_array_equal(axis[pos],dates)
        y = sub.loc[sub.ticker.eq(names[i]),'rv'].to_numpy(float)[-len(axis):]
        if not (y[pos]>0).all() or (names[i]=='IRAO' and (dates==BREAK).any()):
            raise ValueError('invalid session')
        state = u[:,pos+1]
        log[:,i] = logmean(state,v,k)
        far[:,i] = logmean(state,v,23)
        a[:,i] = logmean(state,v,1)-far[:,i]
        b[:,i] = np.log(y[pos])-logmean(u[:,pos],v,1)
    return log,design(log,a,b,far)


def query(sub,names,path,dates,cut,k):
    active = np.ones(len(dates),bool)
    for i,(axis,_,u,v) in enumerate(path):
        pos = axis.searchsorted(dates)-1
        day = axis[pos]
        y = sub.loc[sub.ticker.eq(names[i]),'rv'].to_numpy(float)[-len(axis):]
        if i==0:
            previous = day
        active &= (pos>=0)&(day>=cut)&(day==previous)&(y[pos]>0.)
        if names[i]=='IRAO':
            active &= day!=BREAK
    time = np.where(active,previous,np.datetime64('NaT','D'))
    x = np.zeros((len(dates),17,7))
    raw = np.zeros((len(dates),17))
    if active.any():
        raw[active],x[active,:,1:] = snapshot(sub,names,path,time[active],k)
        x[active,:,0] = 1.
    if (time>=dates).any() or not np.isfinite(x).all():
        raise ValueError('time')
    return time,x,raw


def transition(sub,names,path,dates,cut,k,x,raw):
    ready,keep = calendar(sub,names,dates,cut)
    np.testing.assert_array_equal(ready,x[:,0,0]>0.)
    out = np.empty((keep.sum(),17,14))
    for col,step in [(0,k-1),(7,k)]:
        future,new = snapshot(sub,names,path,dates[keep],step)
        out[:,:,col] = future-raw[keep]
        out[:,:,col+1:col+7] = x[keep,:,1:]-new
    return dates[keep],x[keep,:,1:],out


def project(x,group):
    if group=='J':
        return x
    average = np.broadcast_to(x.mean(axis=1,keepdims=True),x.shape)
    if group=='M':
        return average
    if group!='I':
        raise ValueError(group)
    return x-average


def auxiliary(x,pairs,rule):
    group,kind = rule
    j = 7 if kind=='U' else 0
    z = pairs[:,:,j] if kind!='Z' else np.zeros(x.shape[:2])
    d = x if kind=='F' else pairs[:,:,j+1:j+7]
    return (project(d,group).reshape(-1,6),np.exp(project(z,group)).ravel(),
            np.full(z.size,1./17))


def consistency(pairs,b):
    ell = pairs[:,:,0]-np.einsum('tij,j->ti',pairs[:,:,1:7],b)
    return (np.expm1(ell)-ell).mean() if ell.size else np.nan


def fit(archive,links,cut):
    _,s,v,r,x = [np.concatenate(a) for a in zip(*archive)]
    t,current,pairs = [np.concatenate(a) for a in zip(*links)]
    if (s>=v).any() or (v>=cut).any() or (t>=cut).any() or np.isnat(v).any() or np.isnat(t).any():
        raise ValueError('maturity')
    ok = x[:,0]>0.
    days,ix,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    wt = 1./count[ix]
    np.testing.assert_allclose(np.bincount(ix,weights=wt),np.ones(len(days)))
    direct = x[ok,1:],r[ok],wt
    if len(np.unique(t))!=len(t):
        raise ValueError('duplicate auxiliary')
    params,rows = {},[]
    for rule in RULES[2:]:
        data = direct
        if rule!='Y':
            aux = auxiliary(current,pairs,rule)
            data = aux if rule[1]=='O' else tuple(np.concatenate(a) for a in zip(direct,aux))
        use = min(len(days),len(t))>=22
        b,grad = solve(*data) if use else (np.zeros(6),0.)
        sig = np.linalg.svd(data[0],compute_uv=False)
        rank = (sig>1.e-10*sig[0]).sum() if len(sig) else 0
        params[rule] = use,b
        q = consistency(pairs,b) if rule=='Y' or rule.endswith('R') else np.nan
        rows.append(dict(rule=rule,n=ok.sum(),dates=len(days),transitions=len(t),
                last=str(v[ok].max()) if ok.any() else '',last_t=str(t.max()) if len(t) else '',
                rank=rank,grad=grad,continuation=q,**{f'b{i}':a for i,a in enumerate(b)}))
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    for rule,(ok,coef) in params.items():
        f = xp*np.exp(np.einsum('tij,j->ti',x[:,:,1:],coef))
        if not (np.isfinite(f)&(f>0.)).all():
            raise ValueError('forecast')
        z[rule] = f
        for i,t in enumerate(names):
            changed = np.sum(abs(f[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(ticker=t,rule=rule,active=np.sum(x[:,i,0]>0.) if ok else 0,
                               different=changed))
    return z,counts
