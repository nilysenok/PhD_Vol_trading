"""K456R. Decimal34 through the fitted log correction."""
from decimal import Decimal as D, localcontext
from functools import lru_cache
import numpy as np
import pandas as pd
from .sector_inventory import panels
from .krug453_455 import aligned,ENDS,K
from .krug273_275 import apply

ZERO = D(0)


def dec(v):
    return D.from_float(float(v))


def daily(v):
    a = v[:,7:8]
    l = v[:,:7]
    cross = np.column_stack((a*a,a*l,l*l))
    out = []
    for i in range(63,len(v)):
        ss = cross[i-63:i].sum(0)
        if not ss[0]:
            out.append([ZERO]*3)
            continue
        b = ss[1:8]/ss[0]
        s = ss[8:]-b*ss[1:8]
        if min(s)<=D('1e-27'):
            s = ((l[i-63:i]-a[i-63:i]*b)**2).sum(0)
        if not min(s):
            out.append([ZERO]*3)
            continue
        z = (l[i]-a[i]*b)/np.sqrt(s/63)
        m = z.sum()/7
        out.append([min(D(3),max(D(-3),w)) for w in
                    (m,abs(z).sum()/7,(((z-m)**2).sum()/7).sqrt())])
    return np.asarray(out,dtype=object).reshape(-1,3)


@lru_cache(None)
def tables(period):
    p = panels(ENDS[period])[0]
    indices = pd.DataFrame({j:pd.Series([(dec(r)/dec(e)).ln() for r,e in zip(d.r,d.e)],
                                        index=d.index) for j,d in p.items()})
    by_dates = {}
    result = {}
    for ticker,frame in aligned(period).items():
        key = frame.index.to_numpy().tobytes()
        if key not in by_dates:
            val = daily(indices.loc[frame.index].to_numpy())
            by_dates[key] = (frame.index[63:],np.vstack([[ZERO]*3,val]).cumsum(0))
        result[ticker] = by_dates[key]
    return result


def design(p,period,h):
    dates = np.full(len(p),np.datetime64('NaT','ns'))
    x = np.full((len(p),3),ZERO)
    for t,ix in p.groupby('ticker').indices.items():
        days,cs = tables(period)[t]
        pos = days.searchsorted(p.date.iloc[ix],side='left')
        keep = pos>0
        dates[ix[keep]] = days.to_numpy()[pos[keep]-1]
        ok = (pos>=h)&(dates[ix]>=p.date.to_numpy()[ix]-np.timedelta64(7,'D'))
        x[ix[ok]] = (cs[pos[ok]]-cs[pos[ok]-h])/h
    return p.assign(source_date=dates),x


def solve(stats,k,prior):
    a,b,c,d,e,f,g,h,i = stats.T
    a,d,f = a+k,d+k,f+k
    g,h,i = g+k*prior[0],h+k*prior[1],i+k*prior[2]
    # LDL elimination on a positive definite normal system
    d1,e1 = d-b*b/a,e-b*c/a
    h1 = h-g*b/a
    z = (i-g*c/a-h1*e1/d1)/(f-c*c/a-e1*e1/d1)
    y = (h1-e1*z)/d1
    return np.array([(g-b*y-c*z)/a,y,z])


def cumulative(p,v,groups):
    out = np.empty_like(v)
    for ix in groups:
        t = p.tp.to_numpy()[ix]
        order = np.argsort(t,kind='stable')
        lookup = np.searchsorted(t[order],p.date.to_numpy()[ix],side='left')
        out[ix] = np.vstack([[ZERO]*9,v[ix[order]]]).cumsum(0)[lookup]
    return out


def fit(p,x):
    if not p.tp.gt(p.date).all():
        raise ValueError('Хронология')
    y = np.array([max(D('0.125'),min(D(8),dec(r)/dec(f)))-1 for r,f in zip(p.rv,p.H152_P22)])
    a,b,c = x.T
    v = np.column_stack([a*a,a*b,a*c,b*b,b*c,c*c,a*y,b*y,c*y])
    market = solve(cumulative(p,v,[np.arange(len(p))]),17,[ZERO]*3)
    own = cumulative(p,v,p.groupby('ticker').indices.values())
    for k in K:
        beta = solve(own,k,market)
        bound = D(2).ln()
        j = np.clip((x*beta.T).sum(1),-bound,bound)
        yield k,beta.astype(float),j.astype(float)


def precise(p,period,h):
    with localcontext() as ctx:
        ctx.prec = 34
        p,x = design(p,period,h)
        out = {}
        for k,b,j in fit(p,x):
            pred = apply(p,j)
            np.testing.assert_array_equal(pred[j==0],p.H152_P22[j==0])
            out[f'P{k}'] = p.assign(B=j,b1=b[0],b2=b[1],b3=b[2],
                    x1=x[:,0].astype(float),x2=x[:,1].astype(float),
                    x3=x[:,2].astype(float),**{f'H453_P{k}':pred})
        return out
