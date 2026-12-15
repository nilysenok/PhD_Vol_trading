from models_v2.gl3v.gibrid import queue748 as r
import numpy as np
import pytest


def test_derivative():
    mask=np.zeros((1,136),bool)
    mask[0,0]=True
    y=np.ones((1,17))
    y[0,0]=5
    _,_,l,k=r.derivatives(mask,y,np.ones_like(y))
    f=lambda d: 6*np.logaddexp(0.,d)-5*d
    h=1.e-4
    np.testing.assert_allclose((f(h)-f(-h))/(2*h),-l[0],atol=2.e-10)
    np.testing.assert_allclose((f(h)+f(-h)-2*f(0))/h**2,k[0],atol=5.e-7)


def sample():
    z=np.random.default_rng(42)
    x=z.uniform(-.3,.3,(41,17))
    y=z.exponential(size=x.shape)
    return x,y


def run(x,y):
    s=np.arange(40)
    v=np.tile((s+1)[:,None],(1,136))
    state=r.Fit()
    z,w,_=r.c.state(x[:40])
    state.append(40,s,v,v>0,x[:40],z,w,y[:40],np.ones_like(x[:40]))
    with pytest.raises(ValueError):
        list(state.coefficients(40,True))
    coeff={k:(b,a,t) for k,b,a,t in state.coefficients(41,True)}
    z,w,_=r.c.state(x[40:])
    return coeff,r.positions(x[40:],z,w,coeff)


def test_cut():
    x,y=sample()
    coeff,t=run(x,y)
    y[40]=1.e9
    for b in (y,y[:40]):
        u=run(x,b)[1]
        for k in u:
            np.testing.assert_array_equal(u[k],t[k])
    for m in 'MVH':
        np.testing.assert_allclose(t[m+'I']+t[m+'O'],2*t[m+'Z'],atol=2.e-15)
        assert not np.array_equal(t[m+'S'],t[m+'I'])
    z,w,_=r.c.state(x[40:]*0)
    a=r.positions(x[40:]*0,z,w,coeff)
    for k in a:
        np.testing.assert_array_equal(a[k],a['C'])


def test_empty():
    state=r.Fit()
    for k,b,u,v in state.coefficients(0,False):
        assert not b.any() and u==v==0.
    m=r.derivatives(np.zeros((1,136),bool),np.ones((1,17)),np.ones((1,17)))
    assert not len(m[0])


def test_price():
    x,y=sample()
    _,actions=run(x,y)
    y=y[40:]
    prices={'XP':np.ones_like(y),**{k:np.exp(b) for k,b in actions.items()}}
    for row in r.effects(y,np.ones_like(y),prices,actions):
        def loss(k):
            a=y/prices[k]
            return (a-np.log(a)-1).mean()
        assert abs(loss(row['parent'])-loss(row['rule'])-row['gain'])<1.e-14
