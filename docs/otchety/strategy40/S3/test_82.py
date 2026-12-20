import numpy as np
import once82 as once
from test_81 import example
import phase


def test_new_range():
    g = example()
    g['k'][55:] = True
    g['c'][63:65] = 100.99
    g['c'][69] = 108
    g['c'][70] = 98
    x = phase.signals(g,82)
    assert x['A'][63,0] and not x['A'][64,0]
    assert x['B'][64,0]
    assert not x['C'][68,0] and x['C'][69,0] and not x['C'][70,0]


def test_single():
    state = np.ones((27,1),bool)
    state[10] = False
    o = np.ones((27,1))
    o[2] = np.nan
    args = (o,state,np.ones_like(state),np.zeros(27,int),1,1,False)
    with once.patch.object(once.author70,'_Queue',once.Single):
        x = once.author70.execute(*args)
    assert np.flatnonzero(x['orders'][:,0]>0).tolist()==[0,11]
    assert np.flatnonzero(x['fills'][:,0]>0).tolist()==[13]
    y = once.Once(*args).run()
    for k in x:
        np.testing.assert_array_equal(x[k],y[k])
