import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug261_263 import move


def test_move():
    p = pd.DataFrame(dict(ticker='A',date=[1,2,3],tp=[2,3,4],rv=2.,M=1.,L=1.,
                          D=0.,H152_P22=1.,C=1.,w=0.,f_harj=1.))
    for n in (261,262,263):
        for key,z in move(p,np.zeros(3),np.ones(3),n).items():
            np.testing.assert_array_equal(z.shiftW[:2],0.)
            assert 0<=z.shiftW[2]<=1
            if n==262:
                assert z.shiftW[2]==0
            else:
                assert z.Dnew[2]>0
                assert z.Dnew[2]==z.shiftW[2]*(1 if n==261 else .5)
            np.testing.assert_array_equal(z[f'H{n}_{key}'],1+z.Dnew)
