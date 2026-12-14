import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug264_266 import adjust


def test_adjacent():
    p = pd.DataFrame(dict(ticker='A',date=[1,2,3,4],tp=[2,3,4,5],rv=2.,H152_P22=1.,C=1.))
    for n in (264,265,266):
        for key,z in adjust(p,np.zeros(4),np.array([1.,1.,1.,0.]),n).items():
            f = z[f'H{n}_{key}']
            assert f[0]==f[1]==f[3]==1
            if n==265:
                assert f[2]==1
            else:
                assert 1<f[2]<=2
