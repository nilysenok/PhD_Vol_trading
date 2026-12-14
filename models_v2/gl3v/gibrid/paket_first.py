"""Все три случая первенства к 131-му кругу в блоке Г-005."""
import argparse

import numpy as np
import pandas as pd

from .krug120_122 import layers
from .paket_g005 import DATA, ROOT, KEY, build
from .planki_g004 import summary

NAMES = ('H99_N63','H99_N252','H108_N63')


def components(p,d,rule,period,h):
    pd.testing.assert_frame_equal(p[KEY],d[KEY],check_dtype=False,check_exact=True)
    v,div = layers(d,period,h)
    t = d.M
    if rule.startswith('H108_'):
        ms = []
        for i in (105,106,107):
            for k in (1,2,5):
                path = DATA/f'krug_{i}/H{i}_L{k}_{period}_h{h}.parquet'
                r = pd.read_parquet(path,columns=[*KEY,'M'])
                pd.testing.assert_frame_equal(r[KEY],d[KEY])
                ms.append(r.M)
        t = t*np.mean(ms,axis=0)
    m = t*v/d.baseline
    g = pd.DataFrame(dict(wK=.25*m,wL=.75*m,k=.25*m*p.HARJ_K14,
                          l=.75*m*p.LightGBM_component,D=t*div))
    np.testing.assert_allclose(g.k+g.l+g.D,d[rule],rtol=3e-14,atol=1.e-16)
    return g


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    rounds = [*range(63,66),*range(69,90),*range(93,123),*range(126,132)]
    names = {r['rule'] for n in rounds for r in summary(n) if r['level0']}
    if names!=set(NAMES):
        raise ValueError(names)
    build(args.check,ROOT/'paket/G005_FIRST',DATA/'paket/G005_FIRST',NAMES,components)
