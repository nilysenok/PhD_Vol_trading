from itertools import product
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue771 as x,queue772 as r

U=x.U


def twin(a,b):
    # Both cuts have the same replica values in the moment experiment.
    row=[1,a,b,a,b,a+b,a-b,a-b]
    for v,d in zip(row[1:],(8,8,8,8,16,8,8)):
        row.extend(x.polar(v,d))
    return row+[16,0,1]


def model(fun,offset=0):
    states=list(product((-1,0,1),(0,1),(0,-1)))
    data=np.array([twin(8*U*(g+u),8*U*(g+v)+offset) for g,u,v in states])
    ratios=np.array([fun(g,u,v)*U for g,u,v in states],object)
    return r.measure(r.sums(data,ratios).sum(0))


def test_affine():
    r.mp.dps=65
    a=model(lambda g,u,v:2+g)
    assert a['identified'] and a['divide']
    assert a['J']<1e-11 and a['I']<1e-11 and a['gap']<1e-11
    assert abs(a['beta']-.5)<1e-11 and a['sse']<1e-20
    b=model(lambda g,u,v:2+g*g)
    assert b['sse']>1e-4 and b['gap']<1.e-11
    c=model(lambda g,u,v:2+u-v)
    assert c['J']>.01
    d=model(lambda g,u,v:2+g,round(8*U*np.pi))
    assert d['I']<1e-11 and r.dot(d['m'][0],d['m'][1])<0
    assert r.compare(a,a)['errC']==0


def test_empty_and_selection():
    r.mp.dps=65
    z=np.array([twin(0,0),twin(0,0),twin(8*U,8*U)])
    rows=r.sums(z,np.array([U,2*U,3*U],object))
    d=np.array(['2015-01','2015-02','2015-03'],dtype='datetime64[M]')
    a,f=r.summarize(rows,d)
    assert f['months']==3 and f['failed']==1 and f['dropC']>0
    assert not r.measure(rows[:2].sum(0))['identified']
    empty,info=r.summarize(rows[:0],d[:0])
    assert info['n']==0 and not r.compare(empty,a)['valid']


def test_ratio_and_maturity():
    assert r.ratio(3,2)==1500000000000
    assert r.ratio(3,2**13)==366210938
    assert r.ratio(1,2**13)==122070312
    names=['IRAO']+['B'+str(k) for k in range(16)]
    s=np.array(['2015-01-19','2015-01-21'],dtype='datetime64[D]')
    y=np.ones((2,17))
    z=np.tile(np.array(twin(0,0)),(2,17,1))
    v=np.tile((s+1)[:,None],(1,17))
    xp=y.copy()
    def sample(k,cut,mode=True):
        return r.sample(names,s[:k],y[:k],v[:k],z[:k],xp[:k],cut,mode)
    a=sample(1,s[1])
    assert len(a[0])==16 and len(sample(1,s[1],False)[0])==17
    with pytest.raises(ValueError):
        sample(2,s[1])
    y[1]*=15
    xp[1]*=9
    z[1]=0
    for b,c in zip(a,sample(2,s[1]+2)):
        np.testing.assert_array_equal(b,c)
