import numpy as np


def tape():
    from test_s3_116 import tape as sample
    g,_ = sample(71)
    day = np.arange(71)
    g['hours'] = np.repeat((4+day+day//5*2+(day>18))*24,9)+np.arange(71*9)%9+10
    return g


def test_weeks():
    from s3hold import signals
    g = tape()
    g['c'][:] = 102
    g['o'][:] = 100
    g['o'][90,:] = 101
    g['right'][:,0] = True
    g['k'][:,0] = True
    g['k'][143:146,0] = False
    d = signals(g,133)
    assert d['A'][144,0] and not d['C'][146,0]
    assert d['C'][225,0]
    g['c'][101,0] = np.nan
    assert not signals(g,133)['A'][144,0]


def test_short():
    from s3hold import signals
    g = tape()
    d = signals(g,133)
    g['o'][401:] = np.nan
    g['c'][401:] = np.nan
    g['k'][401:] = g['k'][400]
    e = signals(g,133)
    for k in d:
        np.testing.assert_array_equal(e[k][:401],d[k][:401])
