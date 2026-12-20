import numpy as np


def test_decision():
    from s3hold import signals
    from test_s3_126 import tape
    g = tape(72)
    g['k'][17:20,:] = True
    g['c'][9:18,0] = np.linspace(101,102,9)
    g['c'][9,1] = 103
    d = signals(g,131)
    assert d['A'][17,0] and not d['A'][26,0]
    assert d['A'][20,0] and not d['H'][20,1]
    g['k'] = g['right'].copy()
    d = signals(g,131)
    assert d['C'][17,0] and d['J'][17,1] and not d['C'][17,1]
    assert not d['B'][26,0]
    g['c'][17,0] = 91
    changed = signals(g,131)
    for k in changed:
        np.testing.assert_array_equal(changed[k][:17],d[k][:17])


def test_gaps():
    from s3hold import signals
    from test_s3_116 import tape
    g,_ = tape(110)
    g['c'][78::95,2] = np.nan
    g['o'][78::95,2] = np.nan
    g['k'][78::95,2] = g['k'][77::95,2]
    signals(g,131)
