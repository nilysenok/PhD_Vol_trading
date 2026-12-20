from test_79 import dummy
from cancel87 import plan
import numpy as np


def test_rights():
    f = dummy()
    f.hh = f.close.copy()
    f.seat[:] = False
    f.seat[126:147,:3] = True
    f.seat[147:168,3:6] = True
    rights,events = plan(f,f.close-.1)
    assert (events[:,147]<0).sum(1).tolist()==[3,2,3]
    assert all(v[147].sum()==3 for v in rights.values())
    f.close[147,:] = 10000.
    x,y = plan(f,f.close-.1)
    np.testing.assert_array_equal(y[:,147],events[:,147])
