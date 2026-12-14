"""K548. Separate the composition of opening and subsequent variation from its scale."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug543_545 as scale, krug522_524 as parts
from .krug543_545 import KEY, day, K, ROOT, spell, edge

LEVELS = ['o5','i5','o17','i17','market']
PROFILE = LEVELS+['personal','survival']
FEATURES = ['B',*edge.COMMON[:3],*PROFILE]


def persistence(z):
    n = np.zeros(len(z)+1)
    same = n.copy()
    age = 0
    prev = 0.
    prob = np.zeros(len(z))
    for j,value in enumerate(z):
        if not np.isfinite(value):
            age = 0
            continue
        sign = np.sign(value)
        if age:
            n[age] += 1
            same[age] += sign==prev
        age = (age+1 if sign==prev else 1) if sign else 0
        if age:
            prob[j] = (1+same[age])/(2+n[age])
        prev = sign
    return prob


def composition(x):
    # Compute at close e then search strictly to the left of each request time.
    rows = []
    for t,b in x.groupby('ticker'):
        good = b.rv.gt(0)&~b.broken
        q = b[['boundary','intra','rv']].where(good)
        a,c = q.rolling(5).sum(),q.shift(5).rolling(17).sum()
        total = a.rv+c.rv
        u = pd.DataFrame(dict(o5=a.boundary/total,i5=a.intra/total,
                              o17=c.boundary/total,i17=c.intra/total))
        u['share'] = a.boundary/a.rv-c.boundary/c.rv
        rows.append((b,u))
    if len(rows)!=17:
        raise ValueError('panel')
    result = pd.DataFrame(index=x.index,columns=PROFILE,dtype=float)
    dates = x.date.to_numpy()
    signals = []
    for b,u in rows:
        if not b.date.is_monotonic_increasing or b.date.duplicated().any():
            raise ValueError('dates')
        pos = np.searchsorted(b.date.to_numpy(),dates,side='left')
        signals.append(np.r_[np.nan,u.share.to_numpy()][pos])
    all_signals = np.array(signals)
    for i,(b,u) in enumerate(rows):
        take = x.index.get_indexer(b.index)
        others = all_signals[:,take][np.arange(17)!=i]
        market = others.mean(0)
        z = all_signals[i,take]-market
        result.loc[b.index,PROFILE] = np.column_stack((
            u[LEVELS[:4]].shift().to_numpy(),market,z,persistence(z)))
    return result


@lru_cache(None)
def prepare(end):
    x,z,_ = edge.prepare(end)
    real = parts.history(end)[KEY+['boundary','intra']]
    x = x.merge(real,on=KEY,how='left',validate='one_to_one')
    np.testing.assert_allclose(x.boundary+x.intra,x.rv,atol=1.e-14,rtol=1.e-10)
    x = x.join(composition(x))
    z = z.merge(real.rename(columns={'date':'tp'}),on=['ticker','tp'],how='left',validate='many_to_one')
    z = z.merge(x[KEY+PROFILE],on=KEY,validate='many_to_one')
    np.testing.assert_allclose(z.boundary+z.intra,z.y,atol=1.e-14,rtol=1.e-10)
    return x,z,None


def solve(v,r):
    return scale.root(v,r,np.ones(len(v)),len(v))


def signal(s,h):
    return s[:,0],s[:,0]*s[:,1]**(h+1)


def relative(a,mean,std):
    return np.tanh((a-mean)/std) if std else np.zeros(len(a))


def estimate(w,s,y,o,i,h):
    # y,o,i are all in units of D. The level control is shared by all three tests.
    n = len(y)
    alpha = (o.sum()+11)/(y.sum()+22)
    if not 0<alpha<1:
        raise ValueError('invalid component share')
    steps = []
    ratio = y.copy()
    u = np.ones(n)
    for x in w.T:
        mean = x.mean() if n else 0.
        std = x.std() if n and np.ptp(x) else 0.
        v = relative(x,mean,std)
        gamma = solve(v,ratio)
        u *= np.exp(gamma*v)
        ratio = y/u
        steps.append((mean,std,gamma))
    a,b = signal(s,h)
    first,second = scale.project(w,a),scale.project(w,b)
    v = scale.normalize(w,a,*first)
    coefs = (solve(v,ratio),solve(v,i/((1-alpha)*u)),
             solve(scale.normalize(w,b,*second),ratio))
    return n,alpha,steps,first,second,coefs


def response(w,s,h,params):
    n,alpha,steps,first,second,coefs = params
    u = np.ones(len(w))
    for x,(mean,std,gamma) in zip(w.T,steps):
        u *= np.exp(gamma*relative(x,mean,std))
    a,b = signal(s,h)
    v = scale.normalize(w,a,*first)
    z = scale.normalize(w,b,*second)
    factors = np.stack((np.exp(coefs[0]*v),alpha+(1-alpha)*np.exp(coefs[1]*v),
                        np.exp(coefs[2]*z)),axis=1)
    return u,factors


def baseline(g,h,p,width):
    c = spell.baseline(g,h,*p)[1]
    w = g[edge.COMMON[:3]].to_numpy()
    return c,c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])


def profile(g):
    a = g[PROFILE].to_numpy()
    ok = np.isfinite(a).all(1)
    return ok,a[ok,:5],a[ok,5:]


def fit(data,cut):
    model = day.fit(data,cut)
    train = data[1]
    train = train[(train.tp<cut)&~train.drop_train]
    result = {}
    for (h,t),g in train.groupby(['h','ticker']):
        p = spell.base_fit(g,model[h].loc[t,22])
        c = spell.baseline(g,h,*p)[1]
        w = g[edge.COMMON[:3]].to_numpy()
        width = spell.estimate(w[:,:2],w[:,2],g.y.to_numpy()/c)
        d = baseline(g,h,p,width)[1]
        ok,L,s = profile(g)
        if not (np.isfinite(d)&(d>0)).all():
            raise ValueError('invalid D')
        y,o,i = (g[key].to_numpy()[ok]/d[ok] for key in ['y','boundary','intra'])
        result[h,t] = p,width,estimate(L,s,y,o,i,h)
    return model,result


def adjust(q,h,model):
    stat,result = model
    out = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    rows = []
    for t,g in q.groupby('ticker'):
        ok,w,s = profile(g)
        if (h,t) in result:
            p,width,params = result[h,t]
        else:
            p = (stat[h].loc[t,22],)
            empty = np.zeros(0)
            width = spell.estimate(w[:0,:2],empty,empty)
            params = estimate(w[:0],s[:0],empty,empty,empty,h)
        c,d = baseline(g,h,p,width)
        out.loc[g.index,0] = c
        out.loc[g.index,'v0'] = d
        u = d.copy()
        level,fac = response(w,s,h,params)
        u[ok] *= level
        for j,k in enumerate(K):
            v = u.copy()
            v[ok] *= fac[:,j]
            out.loc[g.index,k] = v
            out.loc[g.index,f'd{k}'] = u
            rows.append(dict(h=h,ticker=t,k=k,n=params[0],alpha=params[1],gamma=params[-1][j],
                             available=int(ok.sum()),changed=int((abs(np.log(fac[:,j]))>1.e-12).sum())))
    return out,rows


if __name__=='__main__':
    check = '--check' in sys.argv
    scale.preflight()
    day.early(545,sys.modules[__name__],check)
    df = pd.read_csv(ROOT/'early_545/validation.csv')
    ref = pd.read_csv(ROOT/'early_544/validation.csv')
    cols = ['branch','block','h','k','n','control']
    pd.testing.assert_frame_equal(df[cols],ref[cols],check_exact=True)
    np.testing.assert_array_equal(df.v0,ref.diagonal)
