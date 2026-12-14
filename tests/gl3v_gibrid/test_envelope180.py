import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.envelope180 import decompose


def test_bound():
    p = pd.DataFrame(dict(ticker=list(range(17))*3,date=np.repeat([1,2,3],17),rv=np.repeat([1.,4.,8.],17)))
    s = decompose(p,np.full(len(p),2.),np.full(len(p),4.)).sum()
    np.testing.assert_allclose(s[['under_share','over_share']],1/3)
    np.testing.assert_allclose(s.lower,1/6)
    np.testing.assert_allclose(s.under,(1-np.log(2))/3)
    np.testing.assert_allclose(s.over,(np.log(2)-.5)/3)
