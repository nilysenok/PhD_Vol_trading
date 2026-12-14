import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug216_218 import align


def test_sign():
    p = pd.DataFrame(dict(ticker=['A','A','B','A'],date=[1,4,4,24]))
    d = pd.DataFrame(dict(ticker='A',tp=range(1,25),a=2.,b=[-1.,1.,0.]+[2.]*21,e=0.))
    for n in (216,217,218):
        z = align(p,d,n)
        np.testing.assert_array_equal(z[[0,2]],0.)
        np.testing.assert_allclose(z[1],{216:[4/3,0,0],217:[0,1/3,0],218:[2,0,0]}[n])
        np.testing.assert_allclose(z[-1,0],0 if n==217 else 2)
        d2 = d.copy()
        d2.loc[d.tp>=4,'a'] = -5.
        np.testing.assert_array_equal(z[:3],align(p,d2,n)[:3])
