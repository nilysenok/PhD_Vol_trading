import numpy as np
from models_v2.gl3v.gibrid import queue802 as r


def test_grid():
    b=np.array([1.,1.,1.,1.,1.,1.,1.,1.,1.])
    x=np.array([1.,1.2,1.2,1.2,1.2,1.2,.9,np.nextafter(1.,2.),1.])
    y=np.array([1.,1.,1.2,1.1,.01,2.,9.,2.,.01])
    tau=.5/np.maximum(b,x)
    p=tau*.5
    val,counts=r.values(b,x,y,p)
    d=np.linspace(-1,1,10001)[:,None]*tau
    gx=np.log1p(x*d)-y*d
    gb=np.log1p(b*d)-y*d
    for k,obj in [('F',gx),('R',np.minimum(gx,gb)),
                  ('D',np.where((x-b)*d>=0,gx,0)),('A',np.where(d>=0,gx,0))]:
        np.testing.assert_allclose(val[k],obj.max(0),atol=1.e-8)
    np.testing.assert_array_equal(val['R'][:4],np.zeros(4))
    assert val['D'][5]==0 and val['D'][3]>0 and val['R'][5]>0
    assert counts['cap'][4] and counts['cap'][6]


def test_aggregation():
    b=np.array([1.,1.2])
    x=b[::-1]
    y=np.full(2,2.)
    w=np.ones(2)/2
    v=r.totals(np.ones(2,bool),w,*r.values(b,x,y,np.zeros(2)))
    assert min(v['Bgain'],v['Xgain'])>v['R']
    assert v['wrong']==2 and v['rejected']==1
    Y=np.full((3,17),2.)
    Y[0,0]=0
    B=np.ones_like(Y)
    X=B*1.2
    w,_,_=r.summarize(Y,B,X,np.zeros_like(Y))
    np.testing.assert_allclose(w.sum(),1)
    assert w.max()>w.min()


def test_cut():
    book=np.random.default_rng(802).lognormal(size=(40,17,4))
    for h in r.prev.H:
        old=r.step(book,h)[0][:30]
        np.testing.assert_array_equal(old,r.step(book[:30].copy(),h)[0])
        copy=book.copy()
        copy[30:]=5.
        np.testing.assert_array_equal(old,r.step(copy,h)[0][:30])
