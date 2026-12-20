import numpy as np


def test_recovery():
    from s3signals import signals
    from test_s3_126 import tape
    g = tape(72)
    g['l'] = g['o']-1
    g['o'][9,0] = 99
    g['l'][9,0] = 98
    g['k'][17:,0] = True
    g['k'][18:,1] = True
    g['o'][9,1] = 99
    g['o'][18,:2] = 98
    g['c'][18:,:2] = 98
    d = signals(g,132)
    assert d['H'][9,0] and not d['A'][9,0] and d['A'][10,0]
    assert d['A'][18,0] and not d['C'][18,1]
    g['c'][8,0] = g['o'][8,0] = np.nan
    assert signals(g,132)['A'][9,0]


def test_constant():
    from s3signals import signals
    from test_s3_116 import tape
    g,_ = tape(120)
    g['l'] = g['o']*.96
    d = signals(g,132)
    prefix = signals({k:v[:450] for k,v in g.items()},132)
    for k in d:
        np.testing.assert_array_equal(prefix[k],d[k][:450])
