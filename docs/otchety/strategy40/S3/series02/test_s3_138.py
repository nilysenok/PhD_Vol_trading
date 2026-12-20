from types import SimpleNamespace
import numpy as np


def data():
    k = np.broadcast_to(np.array([0,1,1,1,0,1,1,1],bool)[:,None],(8,17)).copy()
    fresh = np.ones_like(k)
    fresh[-1,2] = False
    return dict(c=np.ones(k.shape)*100,paid=np.zeros(k.shape),row=np.arange(len(k))>=1,
            fresh=fresh,k=k,hh=np.ones(k.shape))


def test_censor():
    from s3rating import matched
    d = data()
    d['c'][6:,0] *= 1.1
    z = matched(138,d)
    assert z['A'][0]>z['H'][0] and z['B'][0]==z['G'][0]
    assert np.isfinite(z['C'][0]) and np.isnan(z['J'][0])
    assert np.isnan(z['A'][2])
    d['k'][-1,0] = False
    z = matched(138,d)
    assert z['B'][0]==z['G'][0] and z['A'][0]==z['H'][0] and np.isnan(z['C'][0])


def test_calendar():
    from test_s3_116 import tape
    from s3rating import rank
    g,f = tape(140)
    f.on = g['k'][8::9]
    f.passed = np.ones_like(f.on)
    f.seat = np.zeros_like(f.on)
    f.start = np.arange(len(f.ds))//5*5
    for i in np.flatnonzero(f.reset&f.row):
        f.seat[i,np.argsort(-f.hh[i-1])[:3]] = True
    f.seat = f.seat[f.start]
    x,_,_ = rank(138,f,g)
    assert x["B"][:100].any()
    f.close[100:] = 1
    y,_,_ = rank(138,f,g)
    for k in x:
        np.testing.assert_array_equal(x[k][:100],y[k][:100])
