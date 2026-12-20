import numpy as np
import pytest

from audit_overlap import keys, comparison, corr, clusters


def test_common_entry_groups_are_descriptive():
    pnl = dict(a=np.array([5,-3,7,10,4]),b=np.array([5,2,7,10,4]),
               c=np.array([9,-4,8,7,4]),d=np.array([5,2,7,10,4]))
    pos = dict(a={(1,0,1):23},b={(1,0,1):28},c={(1,0,1):24},d={(1,0,-1):28})
    assert clusters(pos,pnl)==[['a','b'],['d']]


def test_overlap_location_timing_and_direction():
    x = np.array([(1,0,1,1,3,7,100,104,4),(2,0,1,1,3,7,99,97,-2),(3,0,0,1,3,7,88,92,0)],
                 dtype=[(k,'i8') for k in 'day j q side buy sell o x net'.split()])
    y = x.copy()
    y['buy'][0] += 1
    y['net'][1] -= 1
    assert keys(x).keys()==keys(y).keys()
    assert comparison(keys(x,True),keys(y,True))==dict(
        n=[2,2],shared=1,common_cents=[-2,-3],only_cents=[4,4],equal_net=0)
    y['side'][1] = -1
    assert comparison(keys(x,True),keys(y,True))['shared']==0
    with pytest.raises(ValueError):
        keys(x[[0,0]])


def test_cent_correlation():
    assert corr([0,0,0],[1,2,3]) is None
    assert corr([1,0,-1],[0,2,4]) == -1
    x = np.array([10**11,0,0,-10**11])
    assert corr(x,x+3)==1
