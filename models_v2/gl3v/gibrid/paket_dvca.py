"""Приложение к кругам 147–149."""
import argparse

import numpy as np
import pandas as pd

from .paket_g005 import DATA, ROOT, KEY, build

NAMES = tuple(f'H{i}_W{k}' for i in (147,148,149) for k in (50,75,100))


def components(p,d,rule,period,h):
    pd.testing.assert_frame_equal(p[KEY],d[KEY],check_dtype=False,check_exact=True)
    np.testing.assert_allclose(d.L,p.LightGBM_component,rtol=1.e-13,atol=1.e-16)
    w = int(rule.split('_W')[1])/100
    g = pd.DataFrame(dict(wK=0.,wL=d.M,k=0.,l=d.M*d.L,D=w*d.J))
    np.testing.assert_allclose(g.k+g.l+g.D,d[rule],rtol=3e-14,atol=1.e-16)
    return g


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    build(args.check,ROOT/'paket/G005_DVCA',DATA/'paket/G005_DVCA',NAMES,components)
