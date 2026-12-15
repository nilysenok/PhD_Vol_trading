import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import orth590 as k,surprise590 as research


def sample(n=125):
    rng = np.random.default_rng(16)
    d = np.datetime64('2015-01-01')+np.arange(n)
    w = np.column_stack((np.ones(n),np.arange(n)%2,rng.normal(size=n),rng.normal(size=n)))
    x = rng.normal(size=n)*.1
    return d,w,x


def test_rank():
    d,w,x = sample()
    assert k.projection(w,w[:,1])[1] is False
    assert k.projection(w[:0],x[:0])[0]==0
    w[:,1] = 1.
    mask,ready,g = k.projection(w,x)
    assert mask==13 and ready and g[1]==0.
    np.testing.assert_allclose(w.T@(x-w@g),0,atol=1.e-13)
    with pytest.raises(ValueError):
        k.surprise(d[::-1],w,x)


def test_archive_month():
    d,w,x = sample()
    ready,v = k.surprise(d,w,x)
    assert not ready[:31].any() and ready[31:].all()
    g = np.linalg.solve(w[:31].T@w[:31],w[:31].T@x[:31])
    np.testing.assert_allclose(v[31:59],w[31:59]@g)
    x[31:] *= -5
    np.testing.assert_array_equal(k.surprise(d,w,x)[1][:59],v[:59])


def test_support():
    d,w,x = sample()
    n = len(d)
    f = pd.DataFrame(dict(date=d,ticker='A',total_up=w[:,1],w2=w[:,2],w3=w[:,3],
                          early5=1.,early22=2.,x=x))
    z = pd.DataFrame(dict(date=d,ticker='A',tp=d+22,y=np.exp(x),drop_train=False))
    z.loc[33,'drop_train'] = True
    z.loc[34,'y'] = 0.
    c = d[75]
    z2 = z.copy()
    z2.loc[z.tp>=c,'y'] = 500.
    f2 = f.copy()
    f2.loc[f.date>=c,'x'] *= -50
    records = []
    for fr,lab in [(f,z),(f2,z2),(f[f.date<c],z[z.tp<c])]:
        a = research.histories(fr,lab,['A','B'])
        b = k.panel(a,c,'G',True)
        assert b['A']['nx']==75 and b['A']['n']==75-22-31-1
        assert b['A']['last_s']==str(c-1) and b['A']['last_tp']==str(c-1)
        assert b['B']['G']==0 and b['B']['D']==b['A']['D']
        records.append(b['A'])
    for later in records[1:]:
        for name,value in records[0].items():
            np.testing.assert_array_equal(value,later[name])
    assert n==125


def test_response():
    x = np.ones(30)
    assert k.solve(x,x)==0.
    assert k.solve(x,x*12)==1.
    assert k.solve(x[:0],x[:0],prior=1)==0
    b = k.solve(x,x*2)
    assert 0.<b<1. and abs(30*(1-2*np.exp(-b))+22*b)<1.e-12
    g = k.pooled(x,x*2,{'A':.9,'B':.1,'C':.3},'A')
    assert abs(30*(1-2*np.exp(-g))+22*(g-.2))<1.e-12
    days,t = k.common(np.array([1,1,1,3]),np.ones(4),np.array([2.,4.,6.,1.]))
    assert days==2 and abs(2-5*np.exp(-t)+22*t)<1.e-12


def test_nested():
    d,w,x = sample()
    y = np.exp(x)
    a,e = k.regress(w,x,y)
    assert e>0
    np.testing.assert_allclose(w.T@(w@a-y+1)+22*a,0.,atol=1.e-12)
    z = y*np.exp(-w@a-e*x)
    assert abs(x@(1-z)+22*e)<1.e-12
    assert k.regress(w,w[:,1],y)[1]==0.
    st = dict(ready=1,I=1.,G=0.,D=0.,X=1.,R=.3,delta=a,eta=e,
              g0=-3.,g1=0.,g2=0.,g3=0.)
    r,f,c = k.actions(w,x,st,'I',True)
    assert c.all() and (r['I']==2.).all() and (f==(x<0)).all()
    for val in k.actions(w,x,dict(st,ready=0),'I',True)[0].values():
        assert (val==1.).all()


def test_mask():
    q = pd.DataFrame(dict(ticker='A',date=pd.date_range('2015-01-01',periods=3),
                          B=[1.,np.nan,1.],total_up=0,early5=1.,early22=1.))
    z = research.inputs(q,pd.DataFrame({5:[1.,2.,3.],'d5':[1.,1.,1.]}),5)
    assert z.index.tolist()==[2]


def test_long_dot_product():
    rng = np.random.default_rng(590)
    for n in (33,64,100,777,2000):
        w = rng.standard_normal((n,4))
        b = rng.standard_normal(4)
        for a,v in ((w,b),(w.T,np.ones(n)),(w.T,w)):
            assert np.isfinite(k.checked(a,v)).all()
    with pytest.raises(ArithmeticError):
        k.checked(np.array([[np.inf]]),np.ones(1))


def test_complete_archives():
    from models_v2.gl3v.gibrid.krug588_590 import ENDS,boundary
    for name,end in ENDS.items():
        b = pd.Period(end,freq='Q')
        assert boundary(name,b)==pd.Timestamp(research.archive_stop(end))
    assert boundary('T2019',pd.Period('2019Q1'))==pd.Timestamp('2018-01-01')
    with pytest.raises(ValueError):
        research.trained(ENDS['T2019'],pd.Timestamp('2020-01-01'))
