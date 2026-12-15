from models_v2.gl3v.gibrid import queue746 as r,queue744 as c
import numpy as np
import pytest


def test_convex():
    x=np.array([.5,-.5])
    y=np.array([1.,2.])
    t=r.solve(x,0.,1.,0.,y)
    assert 0<t<.25
    assert abs(np.sum(x*(y-1/(1+x*t)))+22*t)<1.e-14
    assert r.solve(x,0.,1.,0.,y*100)==.25
    assert r.solve(-x,0.,1.,0.,y*100)==-.25
    assert r.solve(x*0,.2,1.,.125,y)==.125


def test_guard():
    assert r.fit([],3,0)[0]==0
    day=np.arange(100)
    train=(day,day+2,day%17,np.ones(100),np.zeros((100,3,2)))
    with pytest.raises(ValueError):
        r.fit([train],101,0)
    assert r.fit([train],102,0)[1]==0
    v=np.array([['2015-01-20','2015-01-20']],dtype='datetime64[D]')
    assert r.trainmask(['IRAO','SBER'],np.ones((1,2)),v).tolist()==[[False,True]]


def test_rotation():
    y=np.random.default_rng(42).random((7,17))
    y[0,2:]=np.nan
    xp=np.ones_like(y)
    x=np.stack((y.copy(),y.copy()),axis=-1)
    x=np.nan_to_num(x)
    a=r.actions(x,.1,.15,np.arange(17)/100,np.zeros((17,2)))
    np.testing.assert_allclose(a[3]-a[0],np.roll(a[2]-a[0],1,axis=1),rtol=0.,atol=1.e-15)
    changes=dict(zip(['GL','GD','GI','GS'],a))
    rows=list(r.effects(y,np.arange(y.size).reshape(y.shape),xp,changes))
    def score(f):
        v=y/f
        return np.nanmean(v-np.log(v)-1,axis=0).mean()
    assert abs(score(1/(1+a[3]))-score(1/(1+a[2]))-rows[2]['route']-rows[2]['logpart'])<1.e-14


def test_query():
    s=np.array([100])
    a=np.arange(1,151)
    for x in (a[a<100],np.r_[a[a<100],103,144]):
        first=c.issue([a],s,80)[0]
        other=c.issue([x],s,80)[0]
        for h in c.H:
            np.testing.assert_array_equal(r.exposures(first[h]),r.exposures(other[h]))
