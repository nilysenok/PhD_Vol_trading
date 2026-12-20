import numpy as np
import pytest

from audit_rights171 import prior_fills, sessions


def test_s3_rights_need_an_earlier_difference_on_the_same_stock():
    actual = np.zeros((3,17),bool)
    usual = actual.copy()
    actual[1:,2] = True
    done = np.zeros((27,17),int)
    main = done.copy()
    done[9,2] = 1
    done[0,1] = 1
    with pytest.raises(ValueError,match='prior fill'):
        prior_fills(actual,usual,done,main)
    done[8,2] = 1
    assert prior_fills(actual,usual,done,main)==dict(cells=2,days=2,names=1)


def test_s3_rights_whole_sessions_only():
    hours = np.zeros((18,17),bool)
    hours[:9,:3] = True
    assert sessions(hours).sum()==3
    hours[:9,3] = True
    with pytest.raises(ValueError,match='session'):
        sessions(hours)
    hours[1:9,3] = False
    with pytest.raises(ValueError,match='session'):
        sessions(hours)
