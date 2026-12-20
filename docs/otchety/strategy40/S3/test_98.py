import numpy as np
import rules98,peer98


def tape():
    o = np.full((270,3),100.)
    c = o.copy()
    k = np.ones_like(o,bool)
    k[233:] = False
    h = c+np.tile(np.arange(9)[::-1],30)[:,None]+.01
    h[233] = 125
    o[234:236] = 99
    o[234,0] = np.nan
    g = dict(o=o,c=c,h=h,l=c.copy(),month=np.arange(270)//252,k=k,right=np.ones_like(k))
    for f in ('c','h','l'):
        g[f][234,0] = np.nan
    return g


def compare(g,k,d=(1,1)):
    x,y = rules98.features(g),peer98.features(g)
    for a,b in zip(x,y):
        np.testing.assert_array_equal(a,b)
    orders,w,_ = rules98.execute(g,k,x,d)
    q,v = peer98.execute(g,k,y,d)
    for a in q:
        np.testing.assert_array_equal(orders[a],q[a])
    np.testing.assert_array_equal(w,v)
    return w


def test_delay():
    g = tape()
    a,b,c = (compare(g,k) for k in 'ABC')
    assert a[235].all() and not a[236].any()
    assert b[234,0]==1 and b[234,1]==.5 and not b[235].any()
    assert c[241].all() and not c[242].any()
    g['c'][233,1] = 98
    assert not compare(g,'C')[234,1]
    g['o'][234,1] = 99.7
    g['c'][233,1] = 100
    assert not compare(g,'A')[234,1]


def test_right():
    g = tape()
    g['month'][234:] = 1
    g['right'][234:] = False
    for k in 'ABC':
        assert not compare(g,k)[234,1]
        assert not compare(g,k,(1,2))[235,1]


def test_reconcile():
    from audit98 import verify_sales
    g = tape()
    for k in 'ABC':
        feats = rules98.features(g)
        for label,dl in [('main',(1,1)),('both',(2,2))]:
            x,w,_ = rules98.execute(g,k,feats,dl)
            z = dict(g,rights=g['right'],split=feats[0],hour=feats[1])
            z.update({label+'_'+s:v for s,v in x.items()})
            verify_sales(z,k,label,w,np.isfinite(g['o']))
