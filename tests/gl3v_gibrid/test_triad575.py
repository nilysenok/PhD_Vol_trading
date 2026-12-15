from itertools import product
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import triad575 as t


def test_conditional_permutations():
    # Keep D fixed; enumerate every placement of A or of S at fixed counts.
    all_bits = np.array(list(product([False,True],repeat=5)))
    for mask in all_bits:
        if mask.sum()<2:
            continue
        choices = all_bits[(~all_bits[:,~mask]).all(axis=1)]
        m = np.broadcast_to(mask,choices.shape)
        for d in choices:
            marks = np.stack((m,np.broadcast_to(d,m.shape),choices))
            _,s = t.statistics(m,marks)
            for k in range(mask.sum()+1):
                group = choices.sum(1)==k
                assert s[group,0].sum()==0
                if np.array_equal(d,mask):
                    assert s[group,2].sum()==0


def test_reversal():
    rng = np.random.default_rng(42)
    valid = rng.random((300,50))>.2
    mark = rng.random((3,300,50))>.4
    e,base = t.statistics(valid,mark)
    n,reversed_day = t.statistics(valid[:,::-1],mark[:,:,::-1])
    np.testing.assert_array_equal(e,n)
    np.testing.assert_array_equal(reversed_day,base*[1,-1,1])
    assert (base>0).any(0).all()


def test_no_bridge_and_flat():
    cube = np.ones((3,2,6))
    cube[2,0,[1,4]] = np.nan
    out = t.indicators(cube)
    assert np.isnan(out[0,:-1]).all() and out[0,-1]==0.
    np.testing.assert_array_equal(out[1],np.r_[np.zeros(6),1.])


def test_reflection_and_units():
    cube = np.array([[[1.,2.,3.,3.,3.]],[[5.,4.,3.,3.,3.]],[[5.,4.,3.,3.,3.]]])
    a,b = t.indicators(cube),t.indicators(10.-cube)
    np.testing.assert_array_equal(a[0],[1,0,1,0,0,0,1])
    np.testing.assert_array_equal(a[:,:3],b[:,3:6])
    np.testing.assert_array_equal(t.indicators(cube*np.array([3.,7.,50.])[:,None,None]),a)


def test_personal_lag():
    dates = pd.date_range('2015-01-02',periods=6)
    g = {n:pd.DataFrame(np.ones((6,51)),index=dates) for n in t.markets.NAMES}
    x = pd.DataFrame(dict(ticker=['x','x','x','y','y'],date=dates[[0,2,4,0,4]]))
    before = t.lag(x,t.signals(g))
    physical = t.lag(x,t.signals({n:a.iloc[:3] for n,a in g.items()}))
    pd.testing.assert_frame_equal(before,physical)
    for a in g.values():
        a.iloc[3:] = np.nan
    pd.testing.assert_frame_equal(before,t.lag(x,t.signals(g)))
    for a in g.values():
        a.iloc[2] = np.nan
    assert t.lag(x,t.signals(g)).sync_ready.tolist()==[0,1,0,0,1]
    with pytest.raises(ValueError):
        t.lag(x.iloc[::-1],t.signals(g))


def test_min_support_and_constant():
    g = pd.DataFrame(dict(date=pd.date_range('2015-01-02',periods=23),
                          B=1.,y=2.,jump=0.,sync_ready=1.))
    for f in t.FLAGS:
        g[f] = 0.
    g.loc[0,'sync_ready'] = 0.
    assert not t.runner.sample(g.iloc[:-1],t.SPEC)[1][3]
    _,s = t.runner.sample(g,t.SPEC)
    for k in t.K:
        assert s[2][k]==22 and s[3][k,'P'][1][-1]==0.
        assert s[3][k,'P'][1][0]==22
        np.testing.assert_array_equal(t.forecast(g,s,k,'P')[0],t.forecast(g,s,k,'V')[0])


def test_join_legacy():
    old = pd.DataFrame(dict(joint=[3],lead=[1],repeat=[7]))
    new = pd.DataFrame(np.zeros((1,len(t.FIELDS))),columns=t.FIELDS)
    combined = old.join(new,validate='one_to_one')
    pd.testing.assert_frame_equal(combined[old.columns],old)
    assert combined[t.X[63]].item()==0
