import numpy as np
from test_79 import dummy
import rules93,peer93,order_gate,author70,peer70


def test_causal_market():
    f = dummy()
    rng = np.random.default_rng(1289)
    f.close = np.exp(rng.normal(0,.01, f.close.shape).cumsum(0))
    f.close[100:121] = np.arange(21)[:,None]**2+1
    g = dict(lag_index=200.-np.arange(180),aligned=np.ones(180,bool))
    x,z = rules93.plan(f,g)
    assert x['A'][90,0]==.5 and not z['C'][121,3]
    assert (x['B']==.5).any()
    f.close[121:] = 5
    g['aligned'][122] = False
    for func in [rules93.plan,peer93.plan]:
        y,w = func(f,g)
        assert np.all(y['A'][122]==1) and np.all(y['B'][122]==1)
        for k in x:
            np.testing.assert_array_equal(x[k][:122],y[k][:122])
        np.testing.assert_array_equal(w['C'][:122],z['C'][:122])


def test_latch():
    o = np.ones((18,2))
    live = o.astype(bool)
    live[12:] = False
    rights = o.astype(bool)
    gate = np.zeros_like(live)
    gate[3] = True
    gate[7] = True
    o[5,0] = np.nan
    one,two = order_gate.restrict(gate)
    with one,two:
        args = o,live,rights,np.zeros(len(o))
        x = author70.execute(*args)
        y = peer70.execute(*args)
    for k in x:
        np.testing.assert_array_equal(x[k],y[k])
    assert x['held'][5,1] and not x['held'][8,0] and x['held'][9].all()
    assert not x['held'][14].any()
    assert order_gate.model(live,gate,o)[3:12].all()
