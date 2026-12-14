import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug267_269 import counts


def test_known_dates():
    p = pd.DataFrame(dict(ticker='A',date=pd.to_datetime(['2019-01-04','2019-01-07','2019-01-09']),
                          tp=pd.to_datetime(['2019-01-05','2019-01-09','2019-01-10'])))
    np.testing.assert_array_equal(counts(p,1),[[0,1,1],[0,0,0],[0,1,1]])
    z = p.copy()
    z.loc[1,'tp'] = pd.Timestamp('2019-01-11')
    np.testing.assert_array_equal(counts(p,1),counts(z,1))
