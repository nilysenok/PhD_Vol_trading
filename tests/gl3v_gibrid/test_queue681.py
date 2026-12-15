import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue681 as g,screen681 as run


def fake():
    rng=np.random.default_rng(38)
    days=pd.bdate_range('2014-06-02','2016-12-31')
    names=['IRAO']+[f'T{i:02}' for i in range(16)]
    return pd.DataFrame(dict(ticker=np.repeat(names,len(days)),date=list(days)*17,
                             rv=np.exp(rng.normal(size=len(days)*17))/1.e4))


def test_start():
    q=np.ones((23,17))
    q[-2,1]=7
    q[-2,2:10]=np.nan
    x,a=g.states(q)
    assert np.isnan(x[:22]).all()
    assert x[22,0,0]==1./8 and np.isnan(a[22,0,0])
    q[-2,10]=np.nan
    assert np.isnan(g.states(q)[0][22,0]).all()
    assert np.isnan(g.states(q[:21])[0]).all()


@pytest.mark.parametrize('h',[1,5,22])
def test_calendar(h):
    axis,names,q,has=g.matrix(fake())
    assert np.isnan(q[axis==g.BREAK,0]).all() and has[axis==g.BREAK,0].all()
    q[31,1]=np.nan
    has[31,1]=False
    m,v=g.outcomes(q,has,g.states(q)[1],h)
    assert v[30,1]==31+h and v[31,1]<0 and v[30,2]==30+h
    assert np.isnan(m[31,1]) and m[30,1]>0.
    q[:,1]*=15.
    b,_=g.outcomes(q,has,g.states(q)[1],h)
    np.testing.assert_array_equal(m[:,1],b[:,1])
    q[31+h,2:11]=np.nan
    assert np.isnan(g.outcomes(q,has,g.states(q)[1],h)[0][30,1])


def test_laws():
    y=np.tile([0.,1.],11)
    m=np.tile([.5,1.5],11)
    r,_=g.forecast(y,m,np.array([0.,1.,np.nan]))
    assert r[1,0]>1. and r[0,0]<1.
    np.testing.assert_allclose(r[2],[1.,.25,.25,0.,.25,1.])
    assert (r[:,1]>=r[:,3]).all() and (r[:,1]<=r[:,0]).all()
    for x,v in [(y[:21],m[:21]),(y,np.ones_like(m)),(np.ones_like(y),m)]:
        f,info=g.forecast(x,v,y)
        assert not info['ready'] and not info['valid']
        np.testing.assert_array_equal(f[:,1],f[:,4])
    assert g.forecast(y[:0],m[:0],y)[0][0,0]==1.


def test_prefix():
    axis,names,q,has=g.matrix(fake())
    pred,_=g.fit(q,has,140,22,np.array([146]))
    q[146:]=3.
    has[146:]=False
    for end in (146,len(q)):
        z,_=g.fit(q[:end],has[:end],140,22,np.array([146]))
        np.testing.assert_array_equal(pred,z)
    q[:,7]*=5.
    r,_=g.fit(q,has,140,22,np.array([146]))
    np.testing.assert_array_equal(pred[:,:,7],r[:,:,7])
    with pytest.raises(ValueError):
        g.fit(q,has,150,22,np.array([146]))


def test_full():
    data=dict(support=[],dates=[],ledger=[])
    samples=[]
    bits=bytearray()
    run.diagnostics('full',2016,fake(),data,bits,samples)
    assert len(samples)==45 and len(data['support'])==765
    assert len(bits)==sum(r['days'] for r in data['ledger'])*17*6*8
    errors=[run.score(*entry)[0] for entry in samples]
    assert len(run.decision(errors))==9
    for r in errors:
        assert r['missing']>=r['h']*17
        assert r['F']-r['tau']==pytest.approx(r['linear']-r['cost'])
    with pytest.raises(ValueError,match='incomplete'):
        run.eligible(data['support'])


def test_date_balance():
    y=np.ones((2,17,6))
    v=np.full((2,17),-1)
    v[0,:]=2
    v[1,0]=3
    target=np.where(v>=0,v,np.nan)
    days=np.arange('2016-01-01','2016-01-05',dtype='datetime64[D]')
    r,_=run.score({},list(range(17)),days,y,target,v)
    assert r['mu']==2.5 and r['tau']==.5
