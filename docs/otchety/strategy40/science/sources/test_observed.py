"""Synthetic tests only, including a zero reading and an absent reading."""
from dataclasses import replace
from datetime import timedelta
import unittest
import numpy as np

if __package__:
    from . import conditional as c
    from .test_conditional import row
    from .observed import predict
else:
    import conditional as c
    from test_conditional import row
    from observed import predict


def panel():
    def sample(k, i, x, z, seen, y):
        return replace(row(k, str(i), x, z, y), x=(x, float(seen)))
    data = [(x,z,True,x+3*z+2) for x in (-1,1) for z in (-1,0,1)]
    data += [(x,0,False,4*x-1) for x in (-1,0,1)]
    train, test = [[sample(d,i,*v) for i,v in enumerate(data)] for d in (1,2)]
    mask = np.array([v[2] for v in data])
    return train, test, mask


class Availability(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.m = panel()

    def compare(self, a, b):
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_exact_fallback(self):
        a,b,m = self.a,self.b,self.m
        p,counts = predict(a,b,m,m)
        base = c._predict(a,b,1.,True)[0]
        self.assertEqual(len(counts),5)
        for ref, extra in [(c.BASE,c.RAW),(c.BASE,c.DELTA),(c.QUAD,c.QDELTA)]:
            np.testing.assert_array_equal(base[ref],p[ref])
            np.testing.assert_array_equal(p[ref][~m],p[extra][~m])
            self.assertTrue(np.any(p[ref][m] != p[extra][m]))

    def test_no_intercept(self):
        a,b,m = self.a,self.b,self.m
        p,_ = predict(a,b,m,m)
        for ref,extra in [(c.BASE,c.DELTA),(c.QUAD,c.QDELTA)]:
            np.testing.assert_allclose((p[extra]-p[ref])[m], [-1.5,0,1.5]*2,atol=1e-12)

    def test_identical_source(self):
        a,b,m = self.a,self.b,self.m
        f = lambda rows:[replace(r,z=(r.x[0]*r.x[1],)) for r in rows]
        p,qty = predict(f(a),f(b),m,m)
        for ref,k in [(c.BASE,c.DELTA),(c.QUAD,c.QDELTA)]:
            self.assertEqual(qty[k],0)
            np.testing.assert_array_equal(p[ref],p[k])

    def test_constant_updated_value(self):
        a,b,m = self.a,self.b,self.m
        x = [replace(r,z=(2*r.x[1],)) for r in a]
        p,qty = predict(x,b,m,m)
        self.assertEqual(qty[c.QDELTA],0)
        np.testing.assert_array_equal(p[c.QDELTA],p[c.QUAD])

    def test_no_historical_update(self):
        a,b,m = self.a,self.b,self.m
        p,_ = predict(a[-3:],b,m[-3:],m,quadratic=False)
        self.assertEqual(len(p),3)
        for k in p:
            np.testing.assert_array_equal(p[c.BASE],p[k])

    def test_fully_observed(self):
        a,b,m = self.a[:6],self.b[:6],self.m[:6]
        p,_ = predict(a,b,m,m)
        for k,values in c._predict(a,b,1.,True)[0].items():
            np.testing.assert_allclose(p[k],values,atol=1e-12)

    def test_outcome_and_future(self):
        a,b,m = self.a,self.b,self.m
        p,_ = predict(a,b,m,m)
        q,_ = predict(a,[replace(r, gross=0, fee=0, fill=None, exit=None) for r in b],m,m)
        self.compare(p,q)
        late = [replace(a[0],known=b[0].order-timedelta(hours=2))]+a[1:]
        with self.assertRaises(ValueError):
            predict(late,b,m,m)

    def test_bad_mask(self):
        a,b,m = self.a,self.b,self.m
        for bad in (m[:-1], ~m, m.astype(int), m[:,None]):
            with self.assertRaises(ValueError):
                predict(a,b,m,bad)
        with self.assertRaises(ValueError):
            predict(a,[replace(r,x=(r.x[0],0.)) for r in b],m,m)
        with self.assertRaises(ValueError):
            predict(a,b,m,m,penalty=0)

    def test_spurious_prediction_in_imputed_feature(self):
        a,b,m = self.a,self.b,self.m
        # With one continuous predictor, the old projection also acts on missing days.
        def shifted(seq):
            return [replace(r,z=(r.z[0]+r.x[0]*r.x[1],)) for r in seq]
        old = c._predict(shifted(a),shifted(b),1.,True)[0]
        p,_ = predict(shifted(a),shifted(b),m,m)
        self.assertTrue(np.any(np.abs((old[c.DELTA]-old[c.BASE])[~m])>.01))
        np.testing.assert_array_equal(p[c.DELTA][~m],p[c.BASE][~m])
