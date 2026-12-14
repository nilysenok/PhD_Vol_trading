import numpy as np
from models_v2.gl3v.gibrid.dm480 import curves


def test_dm():
    rng = np.random.default_rng(42)
    a = rng.uniform(.1,.8,1000)
    b = rng.uniform(.1,.7,1000)
    out = curves(a,b,1,300)
    assert out['intervals'].startswith('[0,') and out['intervals'].endswith(']')
    assert out['cap_p']<.01
    a = np.zeros(1000)
    a[520] = 10
    assert curves(a,b,5,3)['intervals']=='empty'
