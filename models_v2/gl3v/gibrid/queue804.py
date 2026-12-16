"""K807. Dispersion around the shifted harmonic centre on training histories."""
from itertools import combinations
import numpy as np
from . import queue746 as old

EPS=1.e-12


def mass(x):
    def eff(z):
        return z.sum()**2/np.sum(z*z) if z.sum()>0 else 0.
    if not len(x) or not x.sum():
        return 0.,0.,0.
    i=np.argmax(x)
    return x[i]/x.sum(),eff(x),eff(np.delete(x,i))


def decompose(z):
    if not (np.isfinite(z).all() and (z>0).all()):
        raise ValueError('bad ratio')
    p=z/(1+z)
    m=p.mean() if len(z) else 0.
    if m>=1:
        raise ArithmeticError('centre')
    H=m/(1-m)
    q=(p-m)**2*(1+z)/(1-m)**2
    if len(z) and np.ptp(z)==0:
        q.fill(0.)
    minus=np.where(p<m,q,0.)
    plus=np.where(p>m,q,0.)
    mm,em,lm=mass(minus)
    mp,ep,lp=mass(plus)
    n=len(z)
    a,b=minus.sum()/max(n,1),plus.sum()/max(n,1)
    if n:
        np.testing.assert_allclose(H+a+b,z.mean(),rtol=1.e-11,atol=1.e-11)
    row=dict(n=n,m=m,H=H,minus=a,plus=b,max_m=mm,max_p=mp,
             eff_m=em,eff_p=ep,left_m=lm,left_p=lp,ok=int(n>=22 and min(em,ep,lm,lp)>=2-EPS))
    if not np.isfinite(list(row.values())).all():
        raise ValueError('nonfinite')
    return row,plus


def coincidence(left,right):
    v,a=left
    u,b=right
    d,i,j=np.intersect1d(v,u,assume_unique=True,return_indices=True)
    n=len(d)
    zero=dict(n=n,ok=0,before=0.,after=0.)
    x,y=a[i],b[j]
    if n<22 or min(x.sum(),y.sum())<=0:
        return zero
    w=(x/x.sum())*(y/y.sum())
    pos=np.argmax(w)
    x,y=np.delete(x,pos),np.delete(y,pos)
    if min(x.sum(),y.sum())<=0:
        return zero
    return dict(n=n,ok=1,before=w.sum()-1/n,after=((x/x.sum())*(y/y.sum())).sum()-1/(n-1))


def inversions(a,b):
    def signs(x):
        d=np.subtract.outer(x,x)
        return np.where(abs(d)<=EPS,0,np.sign(d))
    return int(np.triu(signs(a)*signs(b)<0,1).sum())


def measure(history,cut,names):
    detail=[]
    pairs=[]
    summary={}
    stats={}
    common=[]
    short=True
    for src in 'GBU':
        records=history[src]
        old.support(records,cut)
        if records:
            s,v,i,z=map(np.concatenate,zip(*records))
        else:
            v=np.zeros(0,dtype='datetime64[D]')
            i,z=np.zeros(0,int),np.zeros(0)
        stats[src]=[]
        for j,name in enumerate(names):
            dates=v[i==j]
            if len(dates)>1 and not (dates[1:]>dates[:-1]).all():
                raise ValueError('maturity order')
            row,vec=decompose(z[i==j])
            if src=='G':
                common.append((dates,vec))
            detail.append(dict(source=src,ticker=name,**row))
            stats[src].append(row)
        summary[src]=sum(item['ok'] for item in stats[src])
        short &= all(item['n']>=22 for item in stats[src])
    for key,source,target,field in [('gm','G','B','minus'),('gp','G','B','plus'),
                                    ('bm','B','U','minus'),('bp','B','U','plus')]:
        summary[key]=inversions(*[[x[field] for x in stats[src]] for src in (source,target)]) if short else -1
    for i,j in combinations(range(len(names)),2):
        pairs.append(dict(first=names[i],second=names[j],**coincidence(common[i],common[j])))
    summary.update(pairs=sum(a['ok'] for a in pairs),
                   positive=sum(a['before']>EPS for a in pairs),
                   stable=sum(min(a['before'],a['after'])>EPS for a in pairs))
    return detail,pairs,summary
