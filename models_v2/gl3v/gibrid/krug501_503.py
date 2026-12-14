"""К505. Прямое условное среднее c раздельной оценкой скачков."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug159_161 import source, warmup, ENDS, K, run
from .krug141_143 import lookup, KEY
from .jump_input315 import target, raw
from .state66 import design
from .krug150_152 import sums


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_split502.py','tests/gl3v_gibrid/test_transfer503.py'],check=True)


def breadth(p,period):
    data = raw(ENDS[period])
    names = sorted(data.ticker.unique())
    if len(names)!=17:
        raise ValueError('Вселенная')
    idx = pd.MultiIndex.from_product([names,p.date.unique()],names=KEY)
    q = idx.to_frame(index=False)
    q['a'] = design(data,q).jump_share.ge(.5).astype(int)
    q['v'] = (lookup(period,141,22).reindex(idx).fillna(0.).to_numpy()>=np.log(2)).astype(int)
    obs = q.set_index(KEY).reindex(pd.MultiIndex.from_frame(p[KEY]))
    np.testing.assert_array_equal(obs.a+2*obs.v,p.state.to_numpy(int)&3)
    g = q.groupby('date')[['a','v']].sum().ge(6).astype(int).reindex(p.date)
    return g.a.to_numpy(),g.v.to_numpy()


def moment(p,y,key,prior=0.,mask=None):
    q = p.assign(cell=key)
    def smooth(by,anchor):
        s,t = sums(q,dict(y=y,n=1.),by,mask)
        return (s+17*anchor)/(t+17)
    return smooth(('ticker','cell'),smooth(('cell',),smooth((),prior)))


def parts(p,j):
    if not (np.isfinite(j)&(j>=0)&(j<=p.rv)).all():
        raise ValueError('Скачок')
    common = (j>=p.rv/2).groupby(p.tp).transform('sum').ge(6)
    return ((p.rv-j)/p.H152_P22,np.where(common,0,j/p.H152_P22),
            np.where(common,j/p.H152_P22,0))


def issue(p,n,k,channels):
    z = np.sum(channels,axis=0)
    if not (np.isfinite(z)&(z>0)).all():
        raise ValueError('Масштаб')
    r = p.C*p.M*(p.w*p.f_harj+(1-p.w)*p.L)
    a = p.C*p.D
    np.testing.assert_allclose(r+a,p.H152_P22,rtol=1.e-12,atol=0.)
    return p.assign(x1=channels[0],x2=channels[1],x3=channels[2],
                    b1=1.,b2=1.,b3=1.,B=np.log(z),**{f'H{n}_P{k}':a+r*z})


def split(p,j,ma,mv):
    reg,own,sync = parts(p,j)
    a = p.state.to_numpy(int)&1
    v = (p.state.to_numpy(int)&2)//2
    nr,oi,ss = moment(p,reg,0,1.),moment(p,own,0),moment(p,sync,0)
    def hurdle(y,g,t):
        hit = y>0
        return moment(p,hit.astype(float),g)*moment(p,y,t,mask=hit)
    return {'P5':issue(p,502,5,[moment(p,reg,a+2*v,1.),oi,ss]),
            'P22':issue(p,502,22,[nr,hurdle(own,a,v),ss]),
            'P63':issue(p,502,63,[nr,oi,hurdle(sync,ma,mv)])}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    if n==502:
        return split(p,target(p),*breadth(p,period))
    if n==503:
        from .transfer503 import triggers,predict
        return predict(p,triggers(p,raw(ENDS[period])))
    raise ValueError(n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'разделение рисков после full и 2019')
