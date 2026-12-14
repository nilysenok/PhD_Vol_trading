import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug240_242 import factors


def test_beta():
    p = pd.DataFrame([(i,t,t+1,np.exp(1.+(i==0))) for t in range(90)
                      for i in range(17) if (t,i)!=(10,1)],
                     columns=['ticker','date','tp','rv']).assign(H152_P22=1.)
    q = pd.DataFrame(dict(ticker=[0,0,0],date=[1,12,80]))
    b = np.array([0,20/15,126/68])
    for n in (240,241,242):
        beta,x = factors(p,q,n)
        np.testing.assert_allclose(beta,b)
        np.testing.assert_array_equal(x[0],0.)
        for i in (1,2):
            np.testing.assert_allclose(x[i],b[i] if n==241 else 2-b[i])
