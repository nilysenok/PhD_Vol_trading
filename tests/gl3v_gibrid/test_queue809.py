import numpy as np
from models_v2.gl3v.gibrid import queue809 as r


def build():
    u=np.zeros((30,17,55),dtype='i8')
    u[:,:,1:3]=[3,50]
    u[:,:,3:5]=r.grid.SCALE//2
    u[:,:,5:]=1
    u[:,:,6:9]=[-1,-10,2]
    return u


def test_signs_and_grid():
    a=build()
    B=np.full(a.shape[:2],152.e-20)
    x,ok=r.transform(a,B)
    assert ok.all() and x.shape==(30,17,21)
    assert (x[:,:,15]>0).all() and (x[:,:,16]>0).all()
    assert (x[:,:,17]>0).all() and (x[:,:,17]>x[:,:,20]).all()
    np.testing.assert_allclose(x[:,:,1],1./2)
    a[0,0,1]=2
    a[1,0,5:]=r.grid.NA
    a[1,0,6]=-1
    a[1,0,2]=1
    a[2,-8:,0]=2
    z,h=r.transform(a,B)
    assert not h[:2,0].any() and not z[:2,0].any() and not h[2].any()
    assert not z[2].any()


def test_training():
    hist=build()
    gen=np.random.default_rng(809)
    hist[:,:,5:]=gen.integers(-20,21,size=(30,17,50))
    hist[:,:,3]=r.grid.SCALE//5
    hist[0,0,15:24]=r.grid.NA
    hist[0,0,2]=41
    start=np.datetime64('2015-01-01')
    dates=start+np.arange(30)
    B=gen.uniform(1.e-17,1.e-16,(30,17))
    y=gen.uniform(0.5,2.,(30,17))
    def run(u,b,y):
        x,ok=r.transform(u,b)
        d,i=np.where(ok[:25])
        info,rows,state=r.eligible([(dates[d],dates[d]+2,i,x[d,i],y[d,i])],start+27)
        assert info['varied']==21 and state is not None
        return r.apply(state,rows,x[27:28],ok[27:28],b[27:28],list(range(17)))[0]
    v=run(hist,B,y)
    assert len(v)==28
    hist[28:]=build()[28:]
    B[28:]*=30
    y[25:]*=1000
    for new in (run(hist,B,y),run(hist[:28],B[:28],y[:25])):
        for k in v:
            np.testing.assert_array_equal(v[k],new[k])
    assert r.eligible([],start)[2] is None
