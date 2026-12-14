"""K519. Comparing memory scales without fitting frozen models."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug513_515 import (raw,design,labels,forecast,source,warmup,run,
                          boundary,ROOT,save,KEY,HS,VAL,K,ENDS)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_memory516.py','tests/gl3v_gibrid/test_memory517.py','tests/gl3v_gibrid/test_peers518.py'],check=True)


def dataset(a):
    x = design(a)
    for indices in x.groupby('ticker').indices.values():
        if len(indices)<=22:
            continue
        w = np.lib.stride_tricks.sliding_window_view(x.rv.to_numpy()[indices][:-1],22)
        ix = indices[22:]
        valid = x.B.iloc[ix].notna().to_numpy()
        x.loc[ix[valid],'A'] = w[valid,-5:].mean(axis=1)
        x.loc[ix[valid],'B'] = w[valid].mean(axis=1)
    if 'A' not in x:
        x['A'] = np.nan
    x['state'] = np.sign(x.A-x.B)*(1+x[63])
    z = labels(x).merge(x[KEY+['A','state']],on=KEY,validate='many_to_one')
    z['D'] = advantage(z.A,z.B,z.r)
    return x,z


def advantage(a,b,r):
    return -r*((b-a)/a)-np.log1p((a-b)/b)


def optimum(u,ratio,r,prior):
    if not len(r):
        return prior
    def derivative(w):
        return (u*(r-1/((1-w)+w*ratio))).sum()+22*(w-prior)
    if derivative(0.)>=0:
        return 0.
    if derivative(1.)<=0:
        return 1.
    lo,hi = 0.,1.
    for _ in range(54):
        w = (lo+hi)*.5
        if derivative(w)>0:
            hi = w
        else:
            lo = w
    return (lo+hi)*.5


PRIOR = (0.,.5,.5,0.,0.,0.)


def stats(d,u,ratio,r,prior):
    def shrink(v,b):
        return (v.sum()+22*b)/(len(v)+22)
    pos,neg = d>0,d<0
    return (shrink(d,prior[0]),shrink(pos,prior[1]),shrink(neg,prior[2]),
            shrink(d[pos],prior[3]),shrink(-d[neg],prior[4]),
            optimum(u,ratio,r,prior[5]))


def weights(t):
    d,p,n,up,down,w = t
    return (float(d>0),float(p*up>n*down),w)


def parameters(a,cut):
    g = a[(a.tp<cut)&~a.drop_train&a.state.notna()&a.state.ne(0)]
    result = {}
    for (h,state),cell in g.groupby(['h','state']):
        a1,b = cell.A.to_numpy(),cell.B.to_numpy()
        data = (cell.D.to_numpy(),(b-a1)/a1,b/a1,cell.r.to_numpy())
        parent = stats(*data,PRIOR)
        result[h,state,None] = weights(parent)
        for t,ix in cell.groupby('ticker').indices.items():
            result[h,state,t] = weights(stats(*(v[ix] for v in data),parent))
    return result


def adjust(q,h,pars):
    w = np.array([pars.get((h,s,t),pars.get((h,s,None),(0.,0.,0.)))
                 for t,s in zip(q.ticker,q.state)])
    v = pd.DataFrame(index=q.index)
    v[5] = np.where(w[:,0]>0,q.A,q.B)
    v[22] = np.where(w[:,1]>0,q.A,q.B)
    v[63] = q.B/((1-w[:,2])+w[:,2]*(q.B/q.A))
    return v,pd.DataFrame(w,index=q.index,columns=list(K))


def validation(branch):
    year = VAL[branch]
    _,a = dataset(raw(f'{year}-12-31'))
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    scores,diagnostics = [],[]
    for block in blocks:
        pars = parameters(a,block.start_time)
        q = a.loc[(a.date>=block.start_time)&(a.tp<=block.end_time)]
        for h,g in q.groupby('h'):
            z = g[g.y>0]
            v,w = adjust(z,h,pars)
            def m(x):
                return x.groupby(z.ticker).mean().mean()
            def loss(f):
                r = z.y/f
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return r-np.log(r)-1
            base,control = loss(z.B),loss(z.A)
            np.testing.assert_allclose(base-control,z.D,rtol=1.e-10,atol=1.e-12)
            for k in K:
                model = loss(v[k])
                scores.append(dict(branch=branch,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                     base=m(base),model=m(model),delta=m(model)-m(base),names=z.ticker.nunique(),
                     control=m(control)))
                if block==blocks[-1]:
                    gain = base-model
                    diagnostics.append(dict(branch=branch,h=h,k=k,weight=m(w[k]),gain=m(gain),
                        positive=m(gain.clip(lower=0)),negative=m((-gain).clip(lower=0)),
                        oracle=m((base-control).clip(lower=0))))
    return scores,diagnostics


@lru_cache(None)
def panels(period):
    return dataset(raw(ENDS[period]))


@lru_cache(None)
def train(period,b):
    return parameters(panels(period)[1],boundary(period,b))


def calculate(base,period,h,n):
    if n==517:
        from .memory517 import calculate as personal
        return personal(base,period,h,n)
    if n==518:
        from .peers518 import calculate as peers
        return peers(base,period,h,n)
    if n!=516:
        raise ValueError(n)
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','A','state']],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0]
    return forecast(p,v,n)


def execute(n,check):
    path = ROOT/f'early_{n}/validation.csv'
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
        raise ValueError('early validation')
    run(n,check,[f'P{k}' for k in K],calculate,'выбор памяти, после full и 2019')


if __name__=='__main__':
    preflight()
    path = ROOT/'early_516'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
