import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug423_425 import controls,build


def test_controls():
    w = np.arange(1.,579.).reshape(2,17,17)
    ix = np.arange(17)
    w[:,ix,ix] = 0.
    assert not controls(w,423).any()
    np.testing.assert_array_equal(controls(w,424)[1],w[1].T)
    a = controls(w,425)
    assert (a[w!=0]!=w[w!=0]).all()
    np.testing.assert_array_equal(np.sort(a,axis=2),np.sort(w,axis=2))
    np.testing.assert_array_equal(controls(a,425),w)


def test_past():
    v = pd.DataFrame(np.exp(np.random.default_rng(42).normal(size=(300,17))),
        index=pd.date_range('2014-01-01',periods=300))
    base = build(v,422,22)
    for n in (423,424,425):
        a = build(v,422,22,lambda w:controls(w,n))
        b = build(v.iloc[:-1],422,22,lambda w:controls(w,n))
        for t in a:
            pd.testing.assert_frame_equal(a[t].iloc[:-1],b[t],check_exact=True)
            np.testing.assert_array_equal(a[t][2],base[t][2])
