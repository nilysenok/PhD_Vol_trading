import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug213_215 import weighted
from models_v2.gl3v.gibrid.krug165_167 import slopes


def test_weights():
    p = pd.DataFrame(dict(ticker=list('ABAAAA'), date=[1,1,2,3,4,5],
                          tp=[2,2,3,4,5,6], rv=[2.,4.,3.,1.,2.,1.], H152_P22=1.))
    x = np.zeros((6,3))
    x[:,0] = 1.
    for k,b in weighted(p,x,215,5):
        np.testing.assert_array_equal(b[:3],0.)
        np.testing.assert_allclose(b[3,0],(1+5*k*2/86)/(1+5*k))
        q = p.copy()
        q.loc[q.tp>=4,'rv'] = 7.
        np.testing.assert_array_equal(b[:5],dict(weighted(q,x,215,5))[k][:5])
        np.testing.assert_array_equal(dict(weighted(p,x,214,1))[k],dict(slopes(p,x))[k])
        np.testing.assert_array_equal(dict(weighted(p,x,213,1))[k],dict(weighted(p,x,215,1))[k])
