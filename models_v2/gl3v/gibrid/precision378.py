"""Контроль без пересчёта потерь. К381_precision."""
import sys
import subprocess
import pandas as pd
import numpy as np
from .krug378_380 import support,apply,preflight
from .g005_outputs import ROOT,DATA


def verify(n,period,h):
    def read(k):
        return pd.read_parquet(DATA/f'krug_{n}/H{n}_P{k}_{period}_h{h}.parquet')
    p = read(5)
    x = p[['x1','x2','x3']].to_numpy()
    for k,b,terms in support(p,x,stable=True):
        old = read(k)
        pd.testing.assert_frame_equal(old[['date','ticker']],p[['date','ticker']])
        w = old.vg+old.vl+old.vc
        mask = (old.vg+old.vl>0)&(w<=.01*(old.vg+old.vl))
        j = (b*x).sum(axis=1).clip(-np.log(2),np.log(2))
        pred = apply(p,j)
        np.testing.assert_allclose(pred,old[f'H{n}_P{k}'],atol=1.e-14,rtol=1.e-12)
        for key,v in dict(u=terms['u'],B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2]).items():
            np.testing.assert_array_equal(v[~mask],old[key][~mask])
        yield p[['ticker','date']].assign(n=n,period=period,h=h,k=k,u=terms['u'],B=j,
                       b1=b[:,0],b2=b[:,1],b3=b[:,2],forecast=pred)[mask]


if __name__=='__main__':
    preflight()
    path = ROOT/'precision378/CONTROL.csv'
    path.parent.mkdir(exist_ok=True)
    data = pd.concat([frame for n in (378,379,380) for period in ('full','T2019','extended')
                      for h in (1,5,22) for frame in verify(n,period,h)])
    if '--check' in sys.argv:
        assert data.to_csv(index=False)==path.read_text()
    else:
        data.to_csv(path,index=False,mode='x')
    print(data.groupby(['n','period']).size())
