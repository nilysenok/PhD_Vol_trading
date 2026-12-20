import numpy as np
import rules102,peer102


def test_breaks():
    t = np.delete(np.arange(270),[10,12,16,19,100])
    h = t//9*24+t%9
    h[105:] += 95
    p = 100+np.arange(len(h),dtype=float)
    p[10] = 100
    k = np.ones_like(t,bool)
    k[11] = False
    right = np.ones_like(k)
    x,y = (m.signals(t,h,p,p,p,p,k,right) for m in (rules102,peer102))
    for s in x:
        np.testing.assert_array_equal(x[s][1],y[s][1])
    assert not x['A'][1][105:155].any() and x['A'][1][155]
    assert not x['B'][1][10] and x['B'][1][20]
    assert not x['C'][1][15] and x['C'][1][35]


def test_prefix():
    rng = np.random.default_rng(411)
    t = np.delete(np.arange(990),[66,70,71,72,73,158,159,192])
    h = t//9*24+t%9
    h[646:] += 115
    p = rng.random(len(t))+1
    k = rng.random(len(t))>.2
    r = rng.random(len(t))>.3
    x = rules102.signals(t,h,p,p,p,p,k,r)
    for length in [175,647,len(t)]:
        y = peer102.signals(*(v[:length] for v in (t,h,p,p,p,p,k,r)))
        for s in x:
            np.testing.assert_array_equal(x[s][1][:length],y[s][1])
