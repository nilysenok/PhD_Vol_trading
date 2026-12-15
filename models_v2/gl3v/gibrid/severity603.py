"""K606. Conditional relative error with a common prior on the two sides."""
import numpy as np
from .odds602 import inputs,past as prior,ref

SINGLE = 'PUD'
SETS = ('P','U','D','PU','PD','UD','PUD')
RULES = ('B','XP','C','A')+SETS+('PE','UE','DE')


def state(flags):
    m,j,w = np.moveaxis(flags,-1,0)
    return 4*m+2*j+w


def past(panel,names,dates,h,b,xp,x):
    i,v,r,_,flags = prior(panel,names,dates,h,xp,xp,x)
    return i,v,r,state(flags)


def conditional(y,k):
    n = len(y)
    high = y>1.
    H = high.sum()
    top = np.maximum(0.,y-1.)
    low = np.maximum(0.,1.-y)
    p,u,d = (H+1.)/(n+2.),(top.sum()+.5)/(H+1.),(low.sum()+.5)/(n-H+1.)
    base = p*(1.+u)+(1.-p)*(1.-d)
    def bins(w):
        return np.asarray(np.bincount(k,weights=w,minlength=8),float)
    count,h,t,l = bins(None),bins(high),bins(top),bins(low)
    m = np.sqrt(n)
    w = (count+1.)/(n+8.)
    if n:
        pk = (h+m*p)/(count+m)
        uk = (t+m*p*u)/(h+m*p)
        dk = (l+m*(1.-p)*d)/(count-h+m*(1.-p))
    else:
        pk,uk,dk = (np.full(8,f) for f in (p,u,d))
    raw = {}
    factors = {}
    for key in SETS:
        a,b,c = (pk if 'P' in key else p,uk if 'U' in key else u,dk if 'D' in key else d)
        val = a*(1.+b)+(1.-a)*(1.-c)
        if not (np.isfinite(val)&(val>0.)).all():
            raise ValueError('level')
        raw[key] = val
        factors[key] = val/np.sum(w*val)
        np.testing.assert_allclose(np.sum(w*factors[key]),1.,rtol=1.e-12)
    if n:
        np.testing.assert_allclose(raw['PUD'],(count+t-l+m*base)/(count+m),rtol=1.e-11,atol=1.e-14)
    np.testing.assert_allclose(raw['PUD'],base+(u+d)*(pk-p)+p*(uk-u)-(1.-p)*(dk-d)
                               +(pk-p)*(uk-u+dk-d),atol=1.e-13,rtol=1.e-10)
    factors['A'] = raw['PUD']
    factors['C'] = np.full(8,base)
    rows = [dict(k=j,n=n,high=H,p=p,u=u,d=d,nk=int(count[j]),hk=int(h[j]),tk=t[j],lk=l[j],
                 wk=w[j],pk=pk[j],uk=uk[j],dk=dk[j],**{r:z[j] for r,z in factors.items()})
            for j in range(8)]
    return ('short' if n<22 else 'single' if H==0 or H==n else 'ok'),factors,rows


def estimate(archive,names,cut):
    who,v,r,k = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any() or (r<0.).any() or not np.isfinite(r).all():
        raise ValueError('history')
    params,rows = [],[]
    for i,name in enumerate(names):
        ids = who==i
        status,factors,parts = conditional(r[ids],k[ids])
        params.append((status,factors))
        last = str(v[ids].max()) if ids.any() else ''
        rows.extend(dict(ticker=name,status=status,last=last,**row) for row in parts)
    return params,rows


def issue(x,xp,b,params,names):
    z = {r:xp.copy() for r in RULES}
    z['B'] = b
    rows = []
    code = state(x)
    for i,name in enumerate(names):
        status,levels = params[i]
        ready = code[:,i,1]>=0
        take = ready&(status=='ok')
        for rule in RULES[2:]:
            lag = rule.endswith('E')
            a = levels[rule[0] if lag else rule]
            ix = code[take,i,0 if lag else 1]
            z[rule][take,i] *= a[ix]
            changed = np.sum(abs(z[rule][:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            rows.append(dict(rule=rule,ticker=name,status=status,missing_x=(~ready).sum(),
                             active=take.sum(),different=changed))
    return z,rows


def breakdown(loss):
    interactions = {}
    for key in SETS:
        gain = loss['XP']-loss[key]
        interactions[key] = gain-sum(v for j,v in interactions.items() if set(j)<set(key))
    without = {'out'+r:loss[SINGLE.replace(r,'')]-loss[SINGLE] for r in SINGLE}
    return dict(**interactions,**without,total=loss['XP']-loss[SINGLE])
