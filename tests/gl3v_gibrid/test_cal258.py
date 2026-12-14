import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug258_260 import reactions


def test_disagreement():
    j = np.array([[1.,0.,1.,0.],[0.,0.,0.,0.],[1.,0.,0.,0.],[1.,0.,0.,0.]])
    d = .75*(j[0]+j[1]+j.mean(axis=0))/3
    p = pd.DataFrame(dict(ticker=list('AABA'),date=[1,2,3,4],tp=[2,3,4,5],
                          rv=5.,M=1.,L=1.,D=d,H152_P22=1+d,C=1.,w=0.,f_harj=1.))
    for n in (258,259,260):
        for key,z in reactions(p,j,n).items():
            np.testing.assert_allclose(z[['cal0','cal1','cal2','cal3']].sum(axis=1),1.)
            np.testing.assert_allclose(z.cal0[:2],5/12)
            if n==258:
                np.testing.assert_allclose(z.cal0[2],5/12)
            else:
                assert z.cal0[2]>5/12
            np.testing.assert_array_equal(z.Dnew[[1,3]],0.)
