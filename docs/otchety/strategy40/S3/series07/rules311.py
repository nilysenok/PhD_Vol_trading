import numpy as np

LIVE = "ABCDEFGIJ"


def sample(d,t):
    ok = d['fresh'][t-2:t].all(axis=0)
    if ok.sum()<9:
        return np.full((3,17),np.nan)
    r = np.full(17,np.nan)
    r[ok] = np.log(d['c'][t-1,ok]/d['c'][t-2,ok])
    return np.vstack((r,np.full(17,np.median(r[ok])),np.full(17,d['fx'][t,2])))


def estimate(window,which):
    r = window[:,0]
    x = window[:,which]
    good = np.isfinite(r)
    count = good.sum(0)
    center = np.where(good,x,0.).sum(0)/np.maximum(count,1)
    delta = np.where(good,x-center,0.)
    var = (delta*delta).sum(0)
    cov = (delta*np.where(good,r,0.)).sum(0)
    return np.round(np.divide(cov,var,out=np.full(17,np.nan),where=(count>=32)&(var>1e-12)),10)


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if 'stack' not in s:
        s['stack']=np.full((len(d['row']),3,17),np.nan)
    x = sample(d,i)
    if d['fx'][i,0]:
        s['stack'][i] = x
    elif key in 'ABC':
        return p.base.copy()
    r,m,z = x.round(10)
    if key in 'ADG':
        condition = ~held[-1] & (r>0)
    elif key in 'BEI':
        condition = held[-1] & (r<0)
    else:
        condition = r<=m
    stop = condition & p.base
    if key in 'ABCDEF' and stop.any():
        w = 2 if key in 'ABC' else 1
        b = estimate(s['stack'][max(i-63,0):i],w)
        if key in 'CF':
            older = estimate(s['stack'][max(i-126,0):max(i-63,0)],w)
            stop &= b*older<0
        else:
            stop &= np.round(b*(z if w==2 else m),10)>=r
    trace[stop]=1
    return p.base & ~stop
