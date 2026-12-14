import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug144_146 import states,adjustment


def test_groups():
    idx = pd.MultiIndex.from_product([list('abcdef'),range(4)],names=['ticker','date'])
    z = pd.Series(0.,index=idx)
    for i,count in enumerate([1,2,5,6]):
        z.loc[(list('abcdef')[:count],i)] = np.log(2)
    assert states(z).loc['a'].tolist()==[1,2,2,3]
    assert states(z).loc['f'].tolist()==[0,0,0,3]


def test_delayed():
    p = pd.DataFrame(dict(tp=[2,3,4],date=[1,2,3],M=1.,D=0.,L=1.,rv=3.))
    st = pd.Series([1,0,1])
    g,c = adjustment(p,st)
    assert g[1]==c[1]==1 and c[2]>g[2]
    p.loc[p.tp>=3,'rv'] = 1e5
    np.testing.assert_array_equal(adjustment(p,st),(g,c))
