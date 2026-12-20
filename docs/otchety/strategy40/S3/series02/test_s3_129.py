import numpy as np


def compare(g):
    import s3fraction,rules129,peer129
    g.update(rules129.features(g))
    np.testing.assert_array_equal(g['support'],peer129.features(g)['support'])
    peer = peer129.plan(g)
    out = {}
    for k,target in rules129.plan(g).items():
        np.testing.assert_array_equal(target,peer[k])
        for delays in ((2,2),(1,1)):
            x,w = rules129.execute(g,k,delays,target)
            y,v = peer129.execute(g,k,delays,target)
            for name in y:
                np.testing.assert_array_equal(x[name],y[name])
            np.testing.assert_array_equal(w,v)
            out[k] = (x,w)
    return out


def test_withdraw():
    from test_s3_126 import tape
    from handover129 import switches
    g = tape(108)
    g['k'] = g['right'].copy()
    g['k'][23] = False
    g['k'][40:44] = False
    g['k'][52] = False
    g['c'] += np.arange(108)[:,None]
    g['right'][54:,1] = False
    out = compare(g)
    assert out['B'][0]['removed'][24,0]
    assert out['B'][1][27,0] and not out['H'][1][27,0]
    assert out['B'][0]['fills'][44,0]==-1
    assert out['B'][0]['fills'][54,1]==-1
    turns = switches(out['A'][0]['held'],g['k'],g['support'],g['right'],np.isfinite(g['o']))
    assert turns[25,0] and turns[26,0]


def test_topup():
    from test_s3_126 import tape
    g = tape(108)
    g['k'][27:] = True
    g['c'][29:,0] += 1
    out = compare(g)
    assert out['C'][1][30,0]==.5 and out['C'][1][31,0]==1
    assert out['J'][1][30,0]==1
    assert out['C'][1][32,1]==.5
