from decimal import Decimal as D, localcontext
import numpy as np
from models_v2.gl3v.gibrid.precision541 import difference


def test_tiny():
    tiny = np.array([1.e-19])
    zero = np.zeros(1)
    assert np.exp(tiny)==1
    assert difference(np.array([2.]),tiny,zero)<0
    assert difference(np.array([2.]),zero,tiny)>0
    assert difference(np.array([2.]),tiny,tiny)==0


def test_identity():
    with localcontext() as ctx:
        ctx.prec = 70
        for r,a,b in [('1.2','0.01','-0.1'),('0.4','-1e-22','1e-22'),('2.2','0','0')]:
            def loss(x):
                y = D(r)*(-D(x)).exp()
                return y-y.ln()-1
            q = difference(*[np.array([float(v)]) for v in (r,a,b)])
            np.testing.assert_allclose(q,float(loss(a)-loss(b)),atol=0.,rtol=1.e-14)
