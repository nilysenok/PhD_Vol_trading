"""Only fictitious opportunities and independent single-label shocks."""
from dataclasses import replace
from datetime import date
import numpy as np
import pytest
import influence as f
from test_conditional import row


def inputs(n=42):
    gen=np.random.default_rng(70)
    mask=gen.random(n+5)>.3
    x=np.column_stack((gen.normal(size=(n+5,3)),mask))
    z=gen.normal(size=(n+5,3))
    z[~mask]=0.
    z[:,2]=z[:,0]+z[:,1]
    result=[replace(row(i,str(i),1.,0.,0.),x=tuple(x[i]),z=tuple(z[i])) for i in range(n+5)]
    return (x[:n],z[:n],mask[:n],x[n:],z[n:],mask[n:]),result[:n],result[n:]


@pytest.mark.parametrize('penalty',[.1,1.,3.])
def test_unit_shocks(penalty):
    params,train,now=inputs()
    w=f.weights(*params,penalty=penalty)
    assert len(w)==5
    for v in w.values():
        np.testing.assert_allclose(v.sum(axis=1),1.,atol=2.e-12)
    for i,r in enumerate(train):
        data=train.copy()
        data[i]=replace(r,gross=1.)
        predictions,_=f.r.predict(data,now,params[2],params[5],penalty=penalty)
        for k,m in w.items():
            np.testing.assert_allclose(m[:,i],predictions[k],rtol=0.,atol=3.e-12)


def test_no_update():
    params,_,_=inputs()
    x,z,a,b,u,m=params
    b[:,-1]=0
    w=f.weights(x,z,a,b,u*0,m&False)
    for target,base in [(f.c.RAW,f.c.BASE),(f.c.DELTA,f.c.BASE),(f.c.QDELTA,f.c.QUAD)]:
        np.testing.assert_array_equal(w[target],w[base])


def test_constant():
    a=np.ones((20,1))
    w=f.weights(a,a,[True]*20,a[:2],a[:2],[True]*2)
    for v in w.values():
        np.testing.assert_allclose(v,1/20)


def test_residual_not_exactly_centered():
    a=np.arange(12.).reshape(4,3)
    y=np.array([5,-2,7,0.])
    u=np.array([[.4,-.1,.2,-.5],[1.,2.,3.,4.]])
    fitted,_=f.c._ridge(a,a,y,.3)
    np.testing.assert_allclose(f._residual(a,u,.3)@y,u@(y-fitted),atol=1.e-12)


@pytest.mark.parametrize('n',[1,17])
@pytest.mark.parametrize('eps',[.1,.001,.0001])
def test_shock(n,eps):
    e=f.example(400,n,eps)
    assert e['by_day']==pytest.approx(1/(40*eps))
    assert e['independent']==pytest.approx(1/(40*eps*np.sqrt(n)))
    assert e['one_day']==pytest.approx(1/(800*eps))
    assert e['all_labels']==pytest.approx(1/(2*eps))


def test_opposite():
    a,b=date(2015,1,1),date(2015,1,2)
    v=f.summarize([3.,-4.,2.],[a,a,b])
    assert (v['one_label'],v['one_day'],v['one_day_bound'],v['all_labels'])==(4.,2.,7.,9.)


@pytest.mark.parametrize('case',['dates','finite','mask','penalty','absent','predictor'])
def test_safety(case):
    (x,z,a,b,u,m),_,_=inputs()
    with pytest.raises(ValueError):
        if case=='dates':
            f.summarize([1.,2.],[date(2018,1,1)])
        elif case=='finite':
            f.summarize([np.nan],[date(2018,1,1)])
        elif case=='mask':
            f.weights(x,z,a,b,u,m.astype(int))
        elif case=='penalty':
            f.weights(x,z,a,b,u,m,penalty=0.)
        elif case=='absent':
            f.weights(x,z+1,a,b,u,m)
        else:
            f.weights(x[:,:-1],z,a,b[:,:-1],u,m)
