"""К614. Transfer of a common repricing to relative risk."""
import numpy as np
from .strip608 import inputs,FIELDS,ref,c
from .order610 import records,solve,past


CHANNELS = 'BAV'
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RFLCUEG')


def center(x):
    return x-x.mean(axis=-1,keepdims=True)


def profile(e):
    m = e.mean(axis=2)
    r = e-m[:,:,None]
    q = np.sqrt(np.mean(r*r,axis=2))
    x = c(np.stack((m,abs(m),q),axis=2))
    x -= x.mean(axis=1,keepdims=True)
    gram = np.einsum('nti,ntj->nij',x,x)+np.eye(3)
    rhs = np.einsum('nti,ntj->nij',x,r)
    t = np.linalg.solve(gram,rhs)
    np.testing.assert_allclose(np.einsum('nij,njk->nik',gram,t),rhs,atol=1.e-12,rtol=1.e-11)
    return np.concatenate((center(c(e.mean(axis=1)))[:,:,None],center(c(t)).transpose(0,2,1)),axis=2)


def synchronized(raw,masks,triple):
    ok = np.all(raw[:,:,0]>0.,axis=1)
    ok &= (masks==((1<<17)-1-(1<<np.arange(17)))).all(axis=1)
    ok &= (triple==triple[:,0:1]).all(axis=(1,2))
    cols = [FIELDS.index(k) for k in ('Dx','Do','De')]
    return ok,raw[:,:,cols].mean(axis=1)


def features(history,dates,news):
    v,e,blocks = [np.concatenate(a) for a in zip(*history)]
    if np.isnat(v).any() or (v[1:]<=v[:-1]).any():
        raise ValueError('order')
    stop = v.searchsorted(dates,side='left')
    ok = stop>=22
    pos = stop[ok,None]+np.arange(-22,0)
    x = np.zeros((len(dates),17,8))
    edges = np.full((len(dates),2),np.datetime64('NaT','D'))
    spans = np.zeros(len(dates),int)
    if ok.any():
        allow,quotes = news
        ready = ok&allow
        x[ready,:,0] = 1.
        if ready.any():
            x[ready,:,1:5] = profile(e[pos[allow[ok]]])
            x[ready,:,5:] = quotes[ready,None,:]
        edges[ok] = v[pos[:,[0,-1]]]
        spans[ok] = 1+np.sum(np.diff(blocks[pos],axis=1)!=0,axis=1)
    if (edges[:,1]>=dates).any() or not np.isfinite(x).all():
        raise ValueError('profile')
    return x,edges,spans


def columns(x,rule):
    channel,method = rule
    j = CHANNELS.index(channel)
    w,k = x[:,1],x[:,2+j]
    if method=='L':
        return w[:,None]
    if method=='F':
        return np.column_stack((w,k))
    z = x[:,{'U':6,'E':7}.get(method,5)]
    if channel=='A':
        z = abs(z)
    product = z*(x[:,8+j] if method=='C' else k)
    if method=='G':
        return np.column_stack((w,k,product,z))
    return np.column_stack((w,k,product))


def expand(x):
    return np.concatenate((x,np.roll(x[:,:,2:5],-1,axis=1)),axis=2)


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
                    rank=rank,grad=grad,**dict(zip(('b0','b1','b2','b3'),np.pad(coef,(0,4-len(coef)))))))
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts,checks = [],[]
    for rule,(ok,coef) in params.items():
        data = columns(x.reshape(-1,11),rule)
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
