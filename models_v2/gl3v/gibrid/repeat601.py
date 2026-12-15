"""K604. Reliability of two prior measurements of relative XP error."""
import numpy as np
from . import revisions596 as ref, pair591 as p
from .state592 import BREAK

N = 17
H = (1,5,22)
RULES = ('B','XP','F','T','C','R','R0','D','DM','D0','H','S','S0','L')


def features(history,dates):
    tilt = np.zeros((len(dates),N),bool)
    bases = np.empty((len(dates),N,3))
    for i,(axis,_,path,v) in enumerate(history):
        pos = axis.searchsorted(dates)
        if pos.min()<2:
            raise ValueError('initial window')
        current = path[:,pos]
        tilt[:,i] = ref.logmean(current,v,1)-ref.logmean(current,v,23)>1.e-10
        bases[:,i,:] = np.stack([np.exp(ref.logmean(current,v,h+1)) for h in H],axis=1)
    return tilt,bases


def mature(panel,names,dates,h,tilt,xp):
    y,tp = p.labels(panel,dates,names,h)
    ok = np.isfinite(y)&(y>=0.)&~np.isnat(tp)
    ok &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    joint = np.unique(tp[ok])
    for i in range(N):
        joint = np.intersect1d(joint,tp[ok[:,i],i],assume_unique=True)
    by_name = np.stack([np.flatnonzero(ok[:,i]&np.isin(tp[:,i],joint))
                        for i in range(N)],axis=1)
    index = by_name,np.arange(N)[None,:]
    if (tp[index]!=joint[:,None]).any() or (dates[by_name]>=joint[:,None]).any():
        raise ValueError('clock')
    return joint,dates[by_name],y[index]/xp[index],tilt[index],xp[index]


def repeat(a,b):
    t,u = (a+b)/2.,(b-a)/2.
    cross = (a*b).mean()
    denom = (t*t).mean()
    noise = (u*u).mean()
    np.testing.assert_allclose(denom-noise,cross,atol=1.e-12,rtol=1.e-10)
    l = np.clip(cross/denom,0.,1.) if denom>1.e-20 else 0.
    ortho = u-t*((t*u).mean()/denom) if denom>1.e-20 else u
    return t,ortho,l,dict(cross=cross,level=denom,noise=noise,reliability=l)


def measurement(r,t):
    a = (1.+r.sum(axis=0))/(1.+len(r))
    counts = np.stack([np.sum(t==s,axis=0) for s in (0,1)])
    total = np.stack([np.where(t==s,r,0.).sum(axis=0) for s in (0,1)])
    q = (17.+total.sum(axis=1))/(17.+counts.sum(axis=1))
    qi = (total+11.*q[:,None])/(counts+11.)
    return a/a.mean()-1.,counts,q,np.log(qi[1]/qi[0])


def tilt_factor(b,t,p):
    return np.where((p>0)&(p<1),np.exp(b*t)/(1.-p+p*np.exp(b)),1.)


def offsets(samples,cut,dates_t,names):
    n = [len(z[0]) for z in samples]
    if len(samples)>2 or any(np.any(a[0]>=cut) for a in samples):
        raise ValueError('archive')
    if len(samples)<2 or min(n)<22:
        reason = 'no_pair' if len(n)<2 else 'short'
        record = [dict(ticker=t,reason=reason,na=0 if len(n)<2 else n[0],nc=n[-1] if n else 0)
                  for t in names]
        return dict.fromkeys(RULES[2:],np.ones(dates_t.shape)),record
    if np.max(samples[0][0])>=np.min(samples[1][1]):
        raise ValueError('overlap')
    aa,cc = [measurement(z[2],z[3]) for z in samples]
    a,ca,qa,da = aa
    c,cb,qb,db = cc
    t,u,l,info = repeat(a,c)
    ratio,flag,xp = [np.concatenate(a) for a in list(zip(*samples))[2:]]
    g = (22.+ratio.mean(axis=1).sum())/(22.+len(ratio))
    p = (xp*flag).sum(axis=0)/xp.sum(axis=0)
    # Exact support for a constant indicator (summation order must not create a new state).
    p[flag.all(axis=0)] = 1.
    p[~flag.any(axis=0)] = 0.
    r = 1.+l*t
    d = u/(1.+abs(u))
    active = (ca>0).all(axis=0)&(cb>0).all(axis=0)
    eta = np.zeros(N)
    sigma = dict(cross=np.nan,level=np.nan,noise=np.nan,reliability=0.)
    if active.sum()>=2:
        left,right = [z[active]-z[active].mean() for z in (da,db)]
        v,_,lam,sigma = repeat(left,right)
        eta[active] = lam*v
    rotated = np.zeros(N)
    rotated[active] = np.roll(eta[active],-1)
    theta = (.5*np.log(qa[1]/qa[0])+.5*np.log(qb[1]/qb[0])
             if (ca.sum(axis=1)>0).all() and (cb.sum(axis=1)>0).all() else 0.)
    def drift(z):
        target = r*np.exp(z)
        return target/target.mean()
    products = dict(F=np.ones(N),T=1.+t,C=1.+c,R=r,R0=np.roll(r,-1),
                    D=drift(d),DM=drift(-d),D0=drift(np.roll(d,-1)))
    for k,b in {'H':theta,'S':theta+eta,'S0':theta+rotated,'L':eta}.items():
        products[k] = r*tilt_factor(b,dates_t,p)
        np.testing.assert_allclose((xp*tilt_factor(b,flag,p)).sum(axis=0),
                                   xp.sum(axis=0),atol=1.e-14,rtol=1.e-10)
    record = [dict(ticker=name,reason='ok',na=n[0],nc=n[1],
        a=a[i],c=c[i],ua=u[i],d=d[i],g=g,theta=theta,p=p[i],eta=eta[i],active=active[i],
        a0=ca[0,i],a1=ca[1,i],c0=cb[0,i],c1=cb[1,i],da=da[i],dc=db[i],
        qa0=qa[0],qa1=qa[1],qc0=qb[0],qc1=qb[1],**info,
        **{'s_'+k:v for k,v in sigma.items()}) for i,name in enumerate(names)]
    return {k:g*x for k,x in products.items()},record


def issue(xp,b,params):
    result = {'B':b,'XP':xp}
    for k in RULES[2:]:
        v = xp*params[k]
        if not (np.isfinite(v)&(v>0)).all():
            raise ValueError('forecast')
        result[k] = v
    return result
