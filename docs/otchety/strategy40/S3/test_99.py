import numpy as np
from test_98 import tape
import rules99,peer99
from test_95 import sample


def compare(g,d=(1,1)):
    s,h = rules99.price(g)
    v,p = peer99.price(g)
    np.testing.assert_allclose(s,v,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(s<1,v<1)
    np.testing.assert_array_equal(h,p)
    x,m = rules99.limit(g,h,d)
    y,n = peer99.limit(g,p,d)
    np.testing.assert_array_equal(m,n)
    for k in x:
        np.testing.assert_array_equal(x[k],y[k])
    w = rules99.split(g,x)
    np.testing.assert_array_equal(w,peer99.split(g,x))
    return s,m,w


def test_limit():
    g = tape()
    g['o'][2] = 101
    g['o'][2,1] = 100*1.003
    g['l'][4] = 102
    g['c'][4] = 109
    s,m,w = compare(g)
    assert m[2,0] and not m[2,1] and not w[:6,0].any()
    assert w[6,0]==.5 and w[7,0]==1
    g['month'][7:] = 1
    assert compare(g)[2][7,0]==.5


def test_uncertainty():
    f,g = sample()
    g['month'] = np.arange(len(g['k']))//189
    g['o'] = g['o'].copy()
    a,m,w = compare(g,(2,1))
    g['o'][720:] *= 2
    b,_,_ = compare(g,(2,1))
    np.testing.assert_allclose(a[:729],b[:729])
    assert (a[:567]==1).all() and (a[729:]<1).any()


def test_audit():
    from audit99 import verify_entries
    from orders99 import execute
    from author70 import execute as standard
    g = tape()
    g['o'][2] = 101
    g['l'][4] = 102
    g['c'][4] = 109
    features = rules99.price(g)
    dl = (1,1)
    ref = standard(g['o'],g['k'],g['right'],g['month'],*dl)
    for k in 'ABC':
        x,w,tr = execute(g,k,features,dl,ref)
        z = dict(g,state=g['k'],rights=g['right'],scale=features[0],main_checks=tr)
        z.update({'main_'+key:v for key,v in x.items()})
        verify_entries(z,{'main_fills':ref['fills']},k,'main',w,np.isfinite(g['o']))
