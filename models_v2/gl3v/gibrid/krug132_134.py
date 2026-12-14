"""Ограничение повторного учёта рыночного напряжения."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug120_122 import layers,DATA,KEY,source,ENDS
from .state66 import design

CAPS = (2,4,8)


def mean_m(base,period,h,names):
    values = []
    for n,key in names:
        path = DATA/f'krug_{n}/H{n}_{key}_{period}_h{h}.parquet'
        p = pd.read_parquet(path,columns=KEY+['M'])
        pd.testing.assert_frame_equal(p[KEY],base[KEY])
        values.append(p.M)
    return np.mean(values,axis=0)


def cap(z,base,b,n,k):
    x = (z-1).clip(lower=0)
    if n==133:
        a = k*np.tanh(x/k)
    else:
        limit = k if n==132 else k/np.sqrt((base/b).clip(lower=1).fillna(1))
        a = np.minimum(x,limit)
    return z.where(z.le(1),1+a)


def calculate(base,period,h,n):
    v,d = layers(base,period,h)
    r = mean_m(base,period,h,[(108,f'N{k}') for k in (5,22,63)])
    t = mean_m(base,period,h,[(j,f'L{k}') for j in (105,106,107) for k in (1,2,5)])
    z = v*t*r/base.baseline
    b = design(source(ENDS[period]),base[KEY]).B
    p = base.assign(V=v,D=d,R=r,T=t,Z=z,B=b)
    out = {}
    for k in CAPS:
        m = cap(z,p.baseline,b,n,k)
        out[f'K{k}'] = p.assign(M=m,**{f'H{n}_K{k}':m*p.baseline+d*t*r})
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(132,133,134))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'K{k}' for k in CAPS],calculate,'общая граница стресса, идея после full и 2019')
