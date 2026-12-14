"""K532. Exact scalar calibration on a training sample with row-specific bounds."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug528_530 as day

FEATURES = ['B','B5']
EXTRA = ('unbounded.csv',)


def optimum(z,low,high):
    if not ((z>=0)&(low>0)&(high>=low)&np.isfinite(z+low+high)).all():
        raise ValueError('invalid calibration')
    # Lower-bound terms vanish after a start, upper-bound terms enter after an end.
    z,low,high = [np.asarray(a,dtype=np.longdouble) for a in (z,low,high)]
    knots = np.r_[0.,np.unique(np.r_[low,high]),np.inf]
    def sweep(x):
        order = x.argsort()
        n = np.searchsorted(x[order],knots[:-1],side='right')
        const = z/x+np.log(x)
        return n,np.r_[0.,z[order].cumsum()][n],np.r_[0.,const[order].cumsum()][n]
    nl,sl,cl = sweep(low)
    nh,sh,ch = sweep(high)
    count = nl-nh+17
    total = sl-sh+17
    b = np.clip(total/count,knots[:-1],knots[1:])
    # Skip a constant common to every interval.
    score = total/b+count*np.log(b)+ch-cl
    return float(b[score<=score.min()+1e-10].min())


def short(x):
    obs = x.rv.where(~x.broken&x.rv.gt(0))
    return obs.groupby(x.ticker).transform(lambda a:a.shift().rolling(5).mean())


@lru_cache(None)
def prepare(end):
    x,z,_ = day.prepare(end)
    x = x.assign(B5=short(x))
    return x,z.merge(x[day.KEY+['B5']],on=day.KEY,validate='many_to_one'),None


def limits(g,stat):
    f = g.B*g.ticker.map(stat[22])
    lo = np.minimum(g.B,g.B5)/f
    hi = np.maximum(g.B,g.B5)/f
    if lo[g.B.notna()].isna().any():
        raise ValueError('incomplete history')
    return f,lo,hi


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    for h,stat in model.items():
        g = z[(z.h==h)&(z.tp<cut)&~z.drop_train]
        f,lo,hi = limits(g,stat)
        r = g.y/f
        b0 = (r.sum()+17)/(len(g)+17)
        tail = r[lo>1]
        bl = (tail.sum()+17*b0)/(len(tail)+17)
        b63 = optimum(r.to_numpy(),lo.to_numpy(),hi.to_numpy())
        result[h] = stat,b0,bl,b63
    return result


def adjust(q,h,model):
    stat,b0,bl,b63 = model[h]
    f,lo,hi = limits(q,stat)
    v = pd.DataFrame({0:f,'v0':f})
    d = f*np.clip(1.,lo,hi)
    details = []
    for k,b in zip(day.K,[b0,np.where(lo>1,bl,b0),b63]):
        v[k] = f*np.clip(b,lo,hi)
        v[f'd{k}'] = d
        v[f'u{k}'] = f*b
        rows = pd.DataFrame(dict(clipped=(b<lo)|(b>hi),changed=np.abs(np.log(v[k]/d))>1.e-12,
                                 floor=lo>1)).groupby(q.ticker).sum()
        for t,g in rows.iterrows():
            details.append(dict(h=h,ticker=t,k=k,n=int(stat.loc[t,'n']),
                b0=b0,bL=bl,b63=b63,**g.to_dict()))
    return v,details


if __name__=='__main__':
    check = '--check' in sys.argv
    day.early(529,sys.modules[__name__],check)
