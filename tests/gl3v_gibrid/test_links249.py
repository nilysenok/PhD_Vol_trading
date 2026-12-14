import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug249_251 import links,neighbors


def test_priors():
    p = pd.DataFrame([(i,t,t+1,1.+2*(i==0)) for t in range(45)
                      for i in range(17)],columns=['ticker','date','tp','rv']).assign(H152_P22=1.)
    prior = pd.Series(np.arange(1.,18.))
    w = links(prior)
    np.testing.assert_array_equal(w.diagonal(),0.)
    np.testing.assert_allclose(w.sum(axis=1),1.)
    q,g = neighbors(p,prior)
    z = p.copy()
    z.loc[z.tp>=32,'rv'] *= 1.5
    q2,g2 = neighbors(z,prior)
    np.testing.assert_array_equal(q[p.date<=32],q2[p.date<=32])
    np.testing.assert_array_equal(g[p.date<=32],g2[p.date<=32])
    np.testing.assert_allclose(q[(p.date>22)&(p.ticker==0)],1.)
    np.testing.assert_array_equal(w,links(prior))
