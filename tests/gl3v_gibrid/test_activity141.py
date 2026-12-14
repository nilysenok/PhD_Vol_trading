import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug141_143 import daily,score
from models_v2.gl3v.gibrid.round_card import create
import pytest


def test_cutoff():
    t = pd.date_range('2018-01-01 10:00',periods=52,freq='10min')
    p = pd.DataFrame(dict(timestamp=t,open=1.,close=2.,volume=1.,high=2.,low=1.))
    assert daily(p)[141].iloc[0]==pytest.approx(6/51)
    p.iloc[-1,3] = 100000
    assert daily(p)[141].iloc[0]==pytest.approx(6/51)
    assert daily(p.iloc[:-4]).isna().all(axis=None)


def test_no_future():
    p = pd.DataFrame(np.ones((9,13)))
    p.iloc[5,0] = 8
    p.iloc[6,:2] = np.nan
    a = score(p,5)
    assert a.iloc[5,0]==pytest.approx(np.log(4))
    assert a.iloc[6].isna().all()
    pd.testing.assert_frame_equal(score(p.iloc[:6],5),a.iloc[:6])


def test_card():
    with pytest.raises(FileExistsError):
        create(141,'141. a 142. b 143. c')
    with pytest.raises(ValueError):
        create(141,'141. a')
