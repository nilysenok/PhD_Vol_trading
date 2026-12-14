"""Разделение уровня и расхождения."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug132_134 import DATA,KEY,CAPS

STEPS = (8,4,2)


def divergence(l,k,n):
    if not ((l>0)&(k>0)&np.isfinite(l)&np.isfinite(k)).all():
        raise ValueError('Недопустимая шкала')
    a = np.log(l/k).clip(-np.log(2),np.log(2))
    return {135:a,136:a.clip(lower=0),137:a.clip(upper=0)}[n]


def scales(base,period,h):
    cols = KEY+['D','T','R']
    ms = []
    first = None
    for i in (132,133,134):
        for k in CAPS:
            path = DATA/f'krug_{i}/H{i}_K{k}_{period}_h{h}.parquet'
            p = pd.read_parquet(path,columns=cols+['M'])
            if first is None:
                pd.testing.assert_frame_equal(p[KEY],base[KEY],check_exact=True)
                first = p[cols]
            else:
                pd.testing.assert_frame_equal(first,p[cols],check_exact=True)
            ms.append(p.M)
    return np.mean(ms,axis=0),first.D*first['T']*first.R


def calculate(base,period,h,n):
    m,d = scales(base,period,h)
    x = pd.read_parquet(DATA/f'krug_44/H44_W75_{period}_h{h}.parquet',columns=KEY+['f_harj','B'])
    pd.testing.assert_frame_equal(base[KEY+['f_harj']],x[KEY+['f_harj']],check_exact=True)
    np.testing.assert_array_equal(base.baseline,.25*x.f_harj+.75*x.B)
    s = divergence(x.B,x.f_harj,n)
    p = base.assign(M=m,D=d,L=x.B,S=s)
    return {f'E{k}':p.assign(**{f'H{n}_E{k}':x.B*np.exp(s/k)*m+d}) for k in STEPS}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(135,136,137))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'E{k}' for k in STEPS],calculate,'расхождение с HAR-J, идея после full и 2019')
