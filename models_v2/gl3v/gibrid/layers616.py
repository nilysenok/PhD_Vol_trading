"""К619. Out-of-sample attribution of market and individual layers."""
import numpy as np
from scipy.special import expit,softmax
from .joint614 import query,past,solve,ref,transition,BREAK

CHANNELS = 'SWJ'
RULES = ('B','XP','M','I','T','F','E','P','U','SR','SC','WR','WC','JR','JC')


def direct(archive,links,cut):
    _,s,v,r,x = [np.concatenate(a) for a in zip(*archive)]
    t = np.concatenate(links)
    if np.isnat(v).any() or (s>=v).any() or (v>=cut).any() or np.isnat(t).any() or (t>=cut).any():
        raise ValueError('maturity')
    ok = x[:,0]>0.
    days,ix,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    wt = 1./count[ix]
    use = min(len(days),len(t))>=22
    b,grad = solve(x[ok,1:],r[ok],wt) if use else (np.zeros(6),0.)
    return b,dict(dates=len(days),transitions=len(t),grad=grad,**{f'b{i}':a for i,a in enumerate(b)})


def attribution(q,scale):
    _,a,b,v = q/scale
    d,e = np.array([a,b]),np.array([v-b,v-a])
    np.testing.assert_allclose(((d+e)/2.).sum(),v,atol=1.e-12)
    z = softmax(q/scale)
    w = dict(F=expit(d),E=expit(e),P=np.full(2,.5),U=np.full(2,expit(v)))
    for label,point in zip(CHANNELS,(expit((d+e)*.5),expit(np.minimum(d,e)),z[1:3]+z[3])):
        w[label+'R'] = point
        w[label+'C'] = point[::-1]
    return w,d,e,z


def state(history,cut):
    if len(history):
        s,t,g = [np.concatenate(a) for a in zip(*history)]
        if (s>=t).any() or (t>=cut).any() or np.isnat(t).any() or (s[1:]<=s[:-1]).any():
            raise ValueError('history')
    else:
        g = np.zeros((0,4))
    q = g.sum(axis=0)
    scale = np.sqrt(1.+np.sum(np.max(abs(g),axis=1)**2))
    w,d,e,z = attribution(q,scale)
    if len(g)<22:
        w = {k:np.zeros(2) for k in w}
    row = dict(n=len(g),last=str(t.max()) if len(g) else '',scale=scale,
               delta=abs(w['SR']-w['JR']).max())
    for label,a in [('q',q),('d',d),('e',e),('prob',z)]:
        row.update({label+str(i):u for i,u in enumerate(a)})
    return w,row


def issue(x,xp,b,coef,w,names):
    y = xp*np.exp(np.einsum('tij,j->ti',x[:,:,1:],coef))
    log = np.log(y/xp)
    m = log.mean(axis=1,keepdims=True)
    i = log-m
    f = {'B':b,'XP':xp,'M':xp*np.exp(m),'I':xp*np.exp(i),'T':y}
    for key,(a,t) in w.items():
        f[key] = xp*np.exp(a*m+t*i)
    counts = []
    for key in RULES[2:]:
        v = f[key]
        if not (np.isfinite(v)&(v>0)).all():
            raise ValueError('prediction')
        for j,t in enumerate(names):
            changed = np.sum(abs(v[:,j]-xp[:,j])>1.e-14+1.e-10*xp[:,j])
            counts.append(dict(ticker=t,rule=key,different=changed))
    return f,counts


def saving(dates,x,y,tp,f,names):
    ok = (x[:,:,0]>0.)&(y>0)&np.isfinite(y)&~np.isnat(tp)
    ok &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    use = ok.any(axis=1)
    if not use.any():
        return (dates[:0],dates[:0],np.empty((0,4))),0.
    loss = []
    for r in ('XP','M','I','T'):
        ratio = np.divide(y,f[r],where=ok,out=np.ones_like(y))
        loss.append(ratio-np.log(ratio)-1.)
    t = np.where(ok,tp,dates[:,None]).max(axis=1)
    m,i = np.log(f['M']/f['XP']),np.log(f['I']/f['XP'])
    cross = (y/f['XP'])*np.expm1(-m)*np.expm1(-i)
    residual = (loss[3]-loss[1]-loss[2]+loss[0]-cross)[ok]
    tol = 1.e-10+1.e-10*abs(cross[ok])
    if (abs(residual)>tol).any():
        raise ValueError('interaction')
    daily = np.stack([a.sum(axis=1)[use]/ok.sum(axis=1)[use] for a in loss],axis=1)
    return (dates[use],t[use],daily[:,0:1]-daily),abs(residual).max()
