import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug231_233 import triples,align


def test_rank():
    frames = {h:pd.DataFrame([(i,t-h,t,i+1,18-i if h==1 else 2 if h==5 else 1+i)
                              for t in (40,41,42) for i in range(17) if (t,i)!=(41,3)],
                             columns=['ticker','date','tp','rv','H152_P22'])
              for h in (1,5,22)}
    d = triples(frames)
    assert len(d)==34 and d.r5.eq(0.).all()
    q = pd.DataFrame(dict(ticker=[0,0,0],date=[40,41,42]))
    np.testing.assert_array_equal(align(q,d,231),[[0,0,0],[1,1,1],[1,1,1]])
    for n in (231,232,233):
        np.testing.assert_array_equal(align(q,d,n),align(q,d[d.tp<42],n))
