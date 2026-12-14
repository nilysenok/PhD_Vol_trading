import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug255_257 import reactions


def test_dividends():
    j = np.array([[1.,0.,1.,0.],[1.,0.,0.,0.],[1.,0.,0.,0.],[1.,0.,0.,0.]])
    d = .75*(j[0]+j[1]+j.mean(axis=0))/3
    p = pd.DataFrame(dict(ticker='A',state=[4,0,4,0],date=[1,2,3,4],tp=[2,3,4,5],
                          rv=5.,M=1.,L=1.,D=d,H152_P22=1+d,C=1.,w=0.,f_harj=1.))
    for n in (255,256,257):
        for key,z in reactions(p,j,n).items():
            f = z[f'H{n}_{key}']
            assert f[0]==1+d[0] and f[1]==f[3]==1
            assert 1+d[2]<f[2]<=1+2*d[2]
            np.testing.assert_array_equal(z.agree,[1.,0.,.25,0.])
