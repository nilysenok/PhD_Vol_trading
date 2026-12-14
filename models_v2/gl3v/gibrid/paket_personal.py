"""Приложение к кругам 150–152."""
import argparse

import numpy as np
import pandas as pd

from .paket_g005 import DATA, ROOT, KEY, build

NAMES = tuple(f'H{i}_P{k}' for i in (150,151,152) for k in (5,22,63))


def components(p,d,rule,period,h):
    pd.testing.assert_frame_equal(p[KEY],d[KEY],check_dtype=False,check_exact=True)
    np.testing.assert_allclose(d.L,p.LightGBM_component,rtol=1.e-13,atol=1.e-16)
    np.testing.assert_allclose(d.f_harj,p.HARJ_K14,rtol=1.e-13,atol=1.e-16)
    a = d.C*d.M*d.w
    b = d.C*d.M*(1-d.w)
    g = pd.DataFrame(dict(wK=a,wL=b,k=a*d.f_harj,l=b*d.L,D=d.C*d.D,w=d.w,C=d.C))
    np.testing.assert_allclose(g.k+g.l+g.D,d[rule],rtol=3e-14,atol=1.e-16)
    return g


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    build(args.check,ROOT/'paket/G005_PERSONAL',DATA/'paket/G005_PERSONAL',NAMES,components)
