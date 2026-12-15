import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import net626 as g, screen626 as run


def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = rng.random(len(x))*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),'rv'] = 0.
    return names,x,d.to_numpy('datetime64[D]')


def test_axes():
    names,panel,axis = fixture()
    x = g.states(panel,names)
    k = axis.searchsorted(np.datetime64('2015-01-20'))
    assert not x[3][k:k+2].any()
    assert not x[3][[168,169,172,173,174]].any()
    d = axis[250:300]
    for h in (1,5,22):
        w,n,last = g.graph(x,d[0],h)
        expected = [i for i in range(250-h-1) if x[3][i] and x[3][i+h+1]
                    and not any(i<=bad<=i+h+1 for bad in (168,173))]
        assert len(expected)==n and str(axis[expected[-1]+h+1])==last
        np.testing.assert_allclose(w.sum(axis=2),1.)
        assert not w[:,g.IDS,g.IDS].any()
        assert all(i not in g.OTHER[i] for i in g.IDS)
        actual = g.signals(x,d[0],d,h)[0]
        bad = panel.copy()
        bad.loc[panel.date>=pd.Timestamp(d[9]),['rv','jump']] = [1.e6,1.e5]
        for sample in (bad,panel.loc[panel.date<pd.Timestamp(d[9])]):
            test = g.signals(g.states(sample,names),d[0],d[:10],h)
            np.testing.assert_array_equal(actual[:10],test[0])
            np.testing.assert_array_equal(w,test[2])
        scaled = panel.copy()
        scaled[['rv','jump']] *= 100.
        np.testing.assert_allclose(g.signals(g.states(scaled,names),d[0],d,h)[0],actual,atol=1.e-13)


def test_control():
    names,panel,axis = fixture()
    x = g.states(panel,names)
    w,_,_ = g.graph(x,axis[400],22)
    a,b = x[1][310:330],x[2][310:330]
    m,z,c = g.summary(a,b,w)
    for i in range(17):
        ix = [k for k in range(17) if k!=i]
        for k,r in enumerate([a,b,(a-a[:,i,None])**2]):
            weights = w[k,i,ix]
            np.testing.assert_allclose(m[:,i,k]+z[:,i,k],(r[:,ix]*weights).sum(axis=1),atol=1.e-13)
            np.testing.assert_allclose(m[:,i,k]+c[:,i,k],(r[:,ix]*np.roll(weights,1)).sum(axis=1),atol=1.e-13)
            assert np.isclose(np.sum(weights**2),np.sum(np.roll(weights,1)**2))


def test_projector():
    v = np.ones(17)
    w = np.arange(17.)
    u = np.eye(17)[0]
    assert len(g.basis([v,v,w,w+1.e-12*u]))==2
    q = g.basis([v,v,w,w+1.e-6*u])
    assert len(q)==3
    np.testing.assert_allclose(g.project(3*w-7*v,q),0.,atol=1.e-12)
    z = g.project(np.eye(17)[3],q)
    np.testing.assert_allclose(g.project(z,q),z,atol=1.e-12)
    assert np.linalg.norm(z)>.1


def test_reciprocal():
    days = np.arange('2015-03-01','2015-04-04',dtype='datetime64[D]')
    y = np.full(len(days),10.)
    a = np.ones_like(y)
    for sign in [-1,1]:
        b,err,total,low,high,stable = g.estimate(sign*a,y,a,days)
        assert b==-.5*sign and err==0. and stable==1
        z = b*a*sign
        ratio = y*(1+z)
        np.testing.assert_allclose((ratio-np.log(ratio))-(y-np.log(y)),z*y-np.log1p(z))
    y[0] = 100.
    y[1:] = 0.
    assert g.estimate(a,y,a,days)[-1]==0
    assert g.estimate(a*0.,y,a,days)==(0.,0.,0.,0.,0.,0)


def test_maturity():
    names,panel,axis = fixture()
    d = axis[200:280]
    x = np.ones((len(d),17,13))
    y = np.ones_like(x[:,:,0])*2.
    f = np.ones_like(y)
    sample = g.train(names,d,x,y,np.tile(d[:,None]+1,(1,17)),f)
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1]+1,x,base)
    out,params = g.apply([sample],d[-1]+2,x,base)
    assert all(v['beta']<0. for v in params)
    for u in g.apply([],d[-1]+2,x,base)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],d[-1]+2,x*0.,base)[0].values():
        np.testing.assert_array_equal(u,f)


def test_no_future():
    names,panel,axis = fixture()
    d = axis[200:280]
    f = np.ones((len(d),17))
    base = dict.fromkeys(g.PARENTS,f)
    a = g.signals(g.states(panel,names),d[0],d,5)[0]
    x,_,_,_ = g.design(a,base)
    sample = g.train(names,d,x,f*2.,np.tile(d[:,None]+1,(1,17)),f)
    bad = panel.copy()
    bad.loc[panel.date>=pd.Timestamp(axis[330]),['rv','jump']] = [1.e6,1.e5]
    examples = []
    for frame in [panel,bad,panel.loc[panel.date<pd.Timestamp(axis[330])]]:
        features = g.signals(g.states(frame,names),axis[300],axis[300:331],5)[0]
        short = dict.fromkeys(g.PARENTS,f[:31])
        latest = g.design(features,short)[0]
        examples.append(g.apply([sample],axis[300],latest,short)[0])
    for key in g.RULES:
        for replay in examples[1:]:
            np.testing.assert_array_equal(examples[0][key],replay[key])


def test_branch():
    names,panel,axis = fixture()
    symbols = {}
    rng = np.random.default_rng(621)
    for block in run.blocks(2016):
        cut,end = np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end)]
        for h in run.f.H:
            xp = np.exp(rng.normal(0.,.1,(len(dates),17)))
            b = rng.normal(0.,.2,xp.shape)
            symbols['full',h,str(block)] = dict(B=xp*.94,XP=xp,T=xp*np.exp(b),
                P=xp*np.exp(.5*b),OR=xp*np.exp(.4*b))
    out,buf = defaultdict(list),io.BytesIO()
    run.branch('full',2016,panel,symbols,out,buf,io.BytesIO())
    assert len(out['ledger'])==255
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert ledger.loc[('2016',1)].eq(ledger.loc[('2016',1),k+'R']).sum()==1
    rows = run.timed_support('full',2016,panel)
    assert len(rows)==12 and sum(r['active'] for r in rows)==9


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)


def test_strict_boundary():
    for sign in (-1.,1.):
        for v,stable in [(1.e-10,0),(np.nextafter(1.e-10,np.inf),1),(np.nextafter(1.e-10,0.),0)]:
            x = np.array([sign,sign*v])
            stats = g.estimate(x,np.zeros(2),np.ones(2),np.arange(2))
            assert stats[-1]==stable
