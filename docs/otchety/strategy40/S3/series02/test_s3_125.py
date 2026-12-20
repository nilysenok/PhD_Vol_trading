import numpy as np


def test_exit():
    from s3signals import signals
    p = np.ones((108,17))
    r = np.zeros_like(p,bool)
    r[:,:3] = True
    k = r.copy()
    k[:36,2] = False
    k[54:,0] = False
    p[54:,0] = .9
    p[54:,2] = 1.1
    g = dict(k=k,c=p,o=p,l=p,right=r)
    x = signals(g,125)
    for name in 'ABCH':
        assert not x[name][62,2] and x[name][63,2]


def test_shorter():
    from s3signals import signals
    from test_s3_116 import tape
    g,f = tape(130)
    g['l'] = g['o'].copy()
    g['l'][13::31,3] = np.nan
    x = signals(g,125)
    y = signals({key:v[:450] for key,v in g.items()},125)
    for key in x:
        np.testing.assert_array_equal(x[key][:450],y[key])
