import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug138_140 import update


@pytest.mark.parametrize('n',[138,139,140])
def test_maturity(n):
    p = pd.DataFrame(dict(date=[1,2,3,4],tp=[2,3,4,5],M=1.,D=0.,L=2.,rv=1.,f_harj=1.))
    out = update(p,n)
    assert (out.iloc[:2]==0).all(axis=None)
    assert (out.iloc[2]<0).all()
    p.loc[p.tp>=3,'rv'] = 1e5
    new = update(p,n)
    pd.testing.assert_frame_equal(new.iloc[:3],out.iloc[:3])
    assert not new.iloc[3].equals(out.iloc[3])
