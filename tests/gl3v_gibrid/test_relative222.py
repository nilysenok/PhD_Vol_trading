import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug222_224 import relative


def test_relative():
    p = pd.DataFrame([(i,t,t+1,1.+2*(i==0),1.) for t in range(10)
                      for i in range(17) if (i,t)!=(5,2)],
                     columns=['ticker','date','tp','rv','H152_P22'])
    for n,r in [(222,51/19),(223,17/9),(224,3.)]:
        q = p.copy()
        q.loc[q.tp>=6,'rv'] *= 1+q.ticker
        for (m,N,v,b),(_,_,v2,b2) in zip(relative(p,n),relative(q,n)):
            np.testing.assert_array_equal(N[p.date==6],4)
            np.testing.assert_allclose(v[(p.date==6)&(p.ticker==0)],(22+4*r)/26)
            np.testing.assert_array_equal(v[p.date<=6],v2[p.date<=6])
            np.testing.assert_array_equal(b[p.date<=6],b2[p.date<=6])
            np.testing.assert_allclose(b[p.date==6].sum(),0,atol=1.e-14)
