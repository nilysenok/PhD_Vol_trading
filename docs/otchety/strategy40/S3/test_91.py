from types import SimpleNamespace
import numpy as np
from size_run import measured
from panel70 import o
from test_79 import dummy


def test_gap():
    f = dummy()
    p = np.arange(179)+100.
    bar = SimpleNamespace(c=p,l=p-2,o=p.copy(),cal=np.delete(np.arange(180),146))
    bar.o[1:64] -= 2
    f.m = SimpleNamespace(bars={'D':dict.fromkeys(o.T,bar)})
    x = measured(91,f,None)
    assert x['B'][127*9,0]==1
    bar.o[64] -= 2
    y = measured(91,f,None)
    assert y['B'][127*9,0]==.5
    for v in y.values():
        np.testing.assert_array_equal(v[146*9],v[147*9])
