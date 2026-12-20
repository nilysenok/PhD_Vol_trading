import numpy as np
from test_81 import example
import expiry84 as x


def test_expiry():
    g = example()
    g['right'] = np.ones_like(g['k'])
    g['c'] += np.random.default_rng(42).uniform(0,.1,g['k'].shape)
    s = x.signals(g,84)
    assert s['A'][60,0] and not s['A1'][60,0]
    assert not s['A'][71,0]


def test_filled():
    state = np.ones((27,2),bool)
    allow = state.copy()
    allow[1:] = False
    x.gate['active'] = allow
    o = state.astype(float)
    o[2,1] = np.nan
    args = (o,state,state,np.zeros(27,int),1,1,False)
    with x.patch.object(x.author70,'_Queue',x.CheckEntry):
        direct = x.author70.execute(*args)
    peer = x.RestrictEntry(*args).run()
    for k in direct:
        np.testing.assert_array_equal(direct[k],peer[k])
    assert direct['held'][-1].tolist()==[True,False]
