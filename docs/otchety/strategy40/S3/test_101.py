import numpy as np
import rules101,peer101


def check(p):
    args = (p,p+.01,p-.01,p)
    a,b = (m.signals(*args) for m in (rules101,peer101))
    for k in a:
        for x,y in zip(a[k],b[k]):
            np.testing.assert_array_equal(x,y)
    return a


def test_recovery():
    p = np.arange(180)*.05+100
    p[90:] += 20
    a = check(p)
    assert a['C'][2][90-27] and not a['C'][1][98-27] and a['C'][1][99-27]
    assert not a['B'][1][115-50] and a['B'][1][116-50]
    p[108] = np.nan
    assert not check(p)['B'][1][116-51]


def test_jump():
    rng = np.random.default_rng(42)
    p = np.exp(rng.normal(0,.01,900).cumsum())
    p[91:104] = np.nan
    x = check(p)
    p[500:] = 1
    y = check(p)
    for k in x:
        for i in [1,2]:
            np.testing.assert_array_equal(x[k][i][x[k][0]<500],y[k][i][y[k][0]<500])
