import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue816 as r
from models_v2.gl3v.gibrid.screen591 import metrics


def inputs():
    y=np.exp(np.random.default_rng(816).normal(size=(30,17,20)))
    match=np.broadcast_to(~np.eye(17,dtype=bool),(30,17,17))
    h=(None,y,np.ones(y.shape[:2],bool),match)
    b=y[:,:,0]+.1
    x=y[:,:,4]+.1
    return h,b,x


def test_order():
    h,b,x=inputs()
    f,ok=r.transform(h,b,x)
    assert ok.all()
    g=h[1].reshape(30,17,4,5)
    g[...,[1,3]]=g[...,[3,1]]
    z,_=r.transform(h,b,x)
    z[...,12]*=-1
    np.testing.assert_allclose(f,z,atol=1.e-14)
    np.testing.assert_allclose(f[...,10],(f[...,5]-f[...,2:5].mean(-1))/2-f[...,7],atol=1.e-14)
    np.testing.assert_allclose(f[...,14],(f[...,7].sum(1,keepdims=True)-f[...,7])/16,atol=1.e-14)


def test_pooled():
    rng=np.random.default_rng(8)
    x=rng.uniform(-1,1,(4,30,1))
    y=rng.exponential(size=(4,30))
    beta,g=r.pooled(x,y)
    assert g<=1.e-11 and np.ptp(beta)==0
    z=x[:,:,0]
    t=beta[0,0]
    assert abs(np.sum(z*(1-y*np.exp(-z*t)))+88*t)<4.e-11
    assert r.fit.penalty(4,'Dg')==(38.5,0.)


def example():
    h,b,x=inputs()
    f,ok=r.transform(h,b,x)
    ok[8:,0]=False
    d,i=np.where(ok)
    s=np.datetime64('2015-01-01')+d
    y=h[1][...,3]
    reps=r.matured(y,ok,x,({k:x.copy() for k in r.WIDTH},[]))
    history=[(s,s+1,i,f[ok],reps)]
    return history,f,ok,b,x,y


def test_stages():
    hist,f,ok,b,x,y=example()
    cut=np.datetime64('2015-04-01')
    info,rows,state=r.eligible(hist,cut)
    assert min(info[k] for k in 'upm')==16
    assert len(state[0])==16
    pred,params=r.apply(state,rows,f,ok,b,x,range(17))
    assert tuple(pred)==r.LABELS and len(params)==272
    for v in pred.values():
        np.testing.assert_array_equal(v[:,0],x[:,0])
    ratios=r.matured(y,ok,x,(pred,params))
    for j,k in enumerate(r.RATIOS[1:],1):
        np.testing.assert_allclose(ratios[:,j],y[ok]/pred[k][ok])
    before=ratios.copy()
    pred['T0'][:]=100.
    np.testing.assert_array_equal(ratios,before)
    with pytest.raises(ValueError):
        r.eligible(hist,hist[0][1].max())


def test_cold_and_alias():
    hist,f,ok,b,x,y=example()
    cut=np.datetime64('2015-04-01')
    _,rows,state=r.eligible([],cut)
    pred,_=r.apply(state,rows,f,ok,b,x,range(17))
    for v in pred.values():
        np.testing.assert_array_equal(v,x)
    hist[0][3][:,10]=hist[0][3][:,3]
    info,_,state=r.eligible(hist,cut)
    assert info['u']==0 and state is None


def test_future():
    hist,f,ok,b,x,y=example()
    _,rows,state=r.eligible(hist,np.datetime64('2015-04-01'))
    def issue(n):
        return r.apply(state,rows,f[:n],ok[:n],b[:n],x[:n],range(17))[0]
    a=issue(30)
    f[13:]*=-.5
    ok[13:]=False
    b[13:]*=.2
    x[13:]*=20
    for new in (issue(13),issue(30)):
        for k in a:
            np.testing.assert_array_equal(new[k][:13],a[k][:13])


def test_switches():
    _,f,ok,b,x,y=example()
    old=r.menu(b,x,x)
    new=r.menu(b,x,b)
    delta=(metrics(y,old)[0]-metrics(y,new)[0])/y.size
    result=r.switches(y,b,x,old,new,delta)
    assert result['toB']==y.size and result['toX']==0
    assert result['gainB']==pytest.approx(delta.sum())
    assert r.switches(y,b,x,new,old,-delta)['gainX']==pytest.approx(-delta.sum())
    np.testing.assert_array_equal(r.menu(b,x,r.grid.boundary(b,x)),x)
    np.testing.assert_array_equal(r.menu(b,b,y),b)
