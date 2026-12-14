"""Стягивание по концентрации поддержки сигнала на датах цели."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug375_377 import source, history, features, warmup, ENDS, K, run
from .krug165_167 import sums, slopes
from .krug186_188 import apply


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_concentration378.py',
                    'tests/gl3v_gibrid/test_blocks375.py'],check=True)


def outer(x,y):
    return (x[:,:,None]*y[:,None,:]).reshape(len(x),9)


def support(p,x,stable=False):
    if p.duplicated(['ticker','tp']).any():
        raise ValueError('Повтор цели')
    v = x*((p.rv/p.H152_P22).clip(1/8,8)-1).to_numpy()[:,None]
    frame = pd.DataFrame(v)
    u = frame.groupby(p.tp.to_numpy()).transform('sum').to_numpy()
    # Суммирование V_i U' по всем i на дату даёт U U'.
    terms = np.column_stack((outer(x,x),outer(v,u),outer(v,v)))
    total = sums(p,terms[:,:18]).T.reshape(len(x),2,3,3)
    own = sums(p,terms,('ticker',)).T.reshape(len(x),3,3,3)
    def solve(A,r):
        return np.linalg.solve(A,r[:,:,None])[:,:,0]
    def bilinear(x,a,y):
        return np.einsum('ni,nij,nj->n',x,a,y)
    for k,b in slopes(p,x):
        r = solve(own[:,0]+k*np.eye(3),x)
        a = k*solve(total[:,0]+17*np.eye(3),r)
        vg = bilinear(a,total[:,1],a)
        vl = bilinear(r,own[:,2],r)
        vc = 2*bilinear(r,own[:,1],a)
        w = vg+vl+vc
        if w.min() < -1e-12:
            raise ValueError('Отрицательная энергия')
        z = (x*b).sum(axis=1)
        if stable:
            mask = (vg+vl>0)&(w<=.01*(vg+vl))
            daily = frame.groupby(p.tp.to_numpy()).sum()
            loc = daily.index.get_indexer(p.tp)
            for i in np.flatnonzero(mask):
                end = daily.index.searchsorted(p.date.iloc[i],side='left')
                own_idx = (loc<end)&(p.ticker.to_numpy()==p.ticker.iloc[i])
                value = daily.to_numpy()[:end]@a[i]
                value[loc[own_idx]] += v[own_idx]@r[i]
                w[i] = z[i]**2 if end==1 else value@value
        den = z*z+w.clip(0)
        u = np.divide(z*z,den,out=np.zeros_like(z),where=den>0)
        yield k,b*u[:,None],dict(vg=vg,vl=vl,vc=vc,z=z,u=u)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n-3))
    out = {}
    for k,b,terms in support(q,x):
        j = (b*x).sum(axis=1).clip(-np.log(2),np.log(2))
        out[f'P{k}'] = q.assign(B=j,x1=x[:,0],x2=x[:,1],x3=x[:,2],b1=b[:,0],b2=b[:,1],
                                 b3=b[:,2],**terms,**{f'H{n}_P{k}':apply(q,j)})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'концентрация по датам после full и 2019')
