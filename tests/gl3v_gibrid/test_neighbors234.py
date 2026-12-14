import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug234_236 import neighbors


def test_neighbors():
    p = pd.DataFrame([(i,t,t+1,1.+2*(i==0)) for t in range(90)
                      for i in range(17) if (t,i)!=(10,1)],
                     columns=['ticker','date','tp','rv']).assign(H152_P22=1.,state=0,L=1.,f_harj=1.)
    for n in (234,235,236):
        q,g = neighbors(p,n)
        np.testing.assert_array_equal(q[p.date<=23],1.)
        np.testing.assert_array_equal(q[p.ticker==0],1.)
        np.testing.assert_allclose(q[(p.date>23)&(p.ticker==1)],18/16)
        np.testing.assert_allclose(g[p.date>23],19/17)
        z = p.copy()
        z.loc[p.tp>=32,'rv'] = 5.
        np.testing.assert_array_equal(q[p.date<=32],neighbors(z,n)[0][p.date<=32])
