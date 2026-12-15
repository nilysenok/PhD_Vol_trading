"""К615. Position, influence and concentration on the complete past panel."""
import numpy as np
from .strip608 import ref,c,p,BREAK
from .share611 import center
from .trust609 import past,solve

CHANNELS = 'RJH'
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RFLCUG')
WIDTH = 13


def measures(y):
    log = np.log(y/y.mean(axis=1,keepdims=True))
    a,b = y[:,:,None],y[:,None,:]
    rank = ((a>b).sum(axis=2)+.5*((a==b).sum(axis=2)-1))/16.
    peers = []
    for i in range(17):
        z = np.delete(y,i,axis=1)
        peers.append((16.*(z*z).sum(axis=1)/z.sum(axis=1)**2-1.)/15.)
    return np.stack((log,rank,np.column_stack(peers)),axis=2)


def statistics(x):
    first,last = x[:,:22],x[:,22:]
    q = last.mean(axis=1)
    delta = q-first.mean(axis=1)
    d,b,h = delta.transpose(2,0,1)
    dev = last[:,:,:,0]-q[:,None,:,0]
    dist = abs(dev)
    ix = np.argmax(dist.max(axis=1,keepdims=True)-dist<=1.e-12,axis=1)
    j = np.take_along_axis(dev,ix[:,None,:],axis=1)[:,0,:]
    return q[:,:,0],d,(b,j,c(d)*h),(abs(b),abs(j),h)


def history(sub,names):
    z = sub.pivot(index='date',columns='ticker',values='rv')[names]
    days = z.index.to_numpy('datetime64[D]')
    y = z.to_numpy(float)
    ok = np.isfinite(y).all(axis=1)&(y>0).all(axis=1)&(days!=BREAK)
    return days[ok],y[ok]


def window(data,dates):
    days,y = data
    stop = days.searchsorted(dates)
    ready = stop>=44
    ids = stop[ready,None]+np.arange(-44,0)
    edges = np.full((len(dates),3),np.datetime64('NaT','D'))
    values = np.zeros((len(dates),17,WIDTH))
    if ready.any():
        edges[ready] = days[ids[:,[0,22,-1]]]
        x = measures(y)[ids]
        q,d,k,control = statistics(x)
        alt = statistics(np.concatenate((x[:,::2],x[:,1::2]),axis=1))[2]
        values[ready,:,0] = 1.
        values[ready,:,2],values[ready,:,3] = center(c(q)),center(c(d))
        for i in range(3):
            values[ready,:,4+3*i:7+3*i] = np.stack(
                [center(c(t[i])) for t in (k,control,alt)],axis=2)
    if (edges[:,2]>=dates).any() or not np.isfinite(values).all():
        raise ValueError('window')
    return values,edges


def features(state,xp):
    x = state.copy()
    x[:,:,1] = center(c(np.log(xp/xp.mean(axis=1,keepdims=True))))*x[:,:,0]
    return x


def expand(x):
    return np.concatenate((x,np.roll(x[:,:,[4,7,10]],-1,axis=1)),axis=2)


def columns(x,rule):
    channel,method = rule
    j = CHANNELS.index(channel)
    w = x[:,1:4]
    if method=='L':
        return w
    k = 4+3*j
    z = np.column_stack((w,x[:,k+1]))
    if method=='F':
        return z
    v = x[:,{'C':13+j,'U':k+2}.get(method,k)]
    if method=='G':
        return np.column_stack((z,v,x[:,0]))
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
        data = columns(x.reshape(-1,16),rule)
        f = xp*np.exp(np.einsum('ij,j->i',data,coef).reshape(xp.shape))
        if not (np.isfinite(f)&(f>0.)).all():
            raise ValueError('forecast')
        z[rule] = f
        deviation = abs(np.log(f/xp).sum(axis=1)).max()
        if rule[1]!='G' and deviation>1.e-10:
            raise ArithmeticError('centering')
        checks.append(dict(rule=rule,deviation=deviation))
        for i,t in enumerate(names):
            changed = np.sum(abs(f[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(ticker=t,rule=rule,active=np.sum(x[:,i,0]>0.) if ok else 0,
                               different=changed))
    return z,counts,checks
