import numpy as np


def test_recover():
    from panel122 import rules122,peer122
    p = np.full((29,17),100.)
    p[23:,:12] = 90
    p[24:,0] = 100
    p[23,16] = 110
    g = dict(c=np.repeat(p,9,axis=0),k=np.ones((29*9,17),bool))
    for module in (rules122,peer122):
        a,b,c,regime,weak = module.features(g)
        assert not a[23,16] and a[24,16] and not b[24,0] and b[25,0]
        assert regime[24,16]==-1 and weak[23]


def test_shorter():
    from panel122 import signals
    from test_s3_116 import tape
    g,f = tape(72)
    g['c'][::53,4] = g['o'][::53,4] = np.nan
    cut = {key:v[:360] for key,v in g.items()}
    full,pre = (signals(v,122) for v in (g,cut))
    for key in full:
        np.testing.assert_array_equal(full[key][:360],pre[key])
