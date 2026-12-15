import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue641 as proj, screen641 as run


def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = rng.random(len(x))*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),['rv','jump']] = 0.
    return names,x,d.to_numpy('datetime64[D]')


def build():
    names,panel,d = fixture()
    raw = np.random.default_rng(636).normal(size=(len(d),17,51))
    raw[:80,5,:10] = np.nan
    return names,panel,d,g.mask(d,names,panel,raw)


def test_axes():
    names,panel,d,raw = build()
    days = d[160:260]
    x,stamp = g.signals(d,raw,days)
    np.testing.assert_array_equal(stamp,d[159:259])
    assert not x[stamp==g.BREAK].any()
    assert x[stamp==d[168],2,0].item()==0
    for n in [1,6,40,63,len(days)]:
        k = d.searchsorted(days[n-1])
        future = raw.copy()
        future[k:] = 0.
        for arr,axis in [(future,d),(raw[:k],d[:k])]:
            test,b = g.signals(axis,arr,days[:n])
            np.testing.assert_array_equal(test,x[:n])
            np.testing.assert_array_equal(b,stamp[:n])
    assert not g.signals(d,raw,d[:1])[0].any()


def test_bars():
    axis = np.arange(3).astype('datetime64[D]')
    dates = pd.date_range('1970-01-02 10:00',periods=52,freq='10min')
    bars = pd.DataFrame(dict(timestamp=dates,open=10.,close=9.))
    a = g.matrix(axis,bars)
    np.testing.assert_array_equal(a[1],np.log(.9))
    assert np.isnan(a[[0,2]]).all()
    with pytest.raises(ValueError):
        g.matrix(axis,pd.concat([bars,bars]))


def test_pairs():
    z = build()[-1][:4]
    x = g.features(z)
    i = 3
    c = []
    for row in z[0].T:
        t = np.delete(row,i)
        t = t[np.isfinite(t)]
        c.append(sum(a*b for j,a in enumerate(t) for l,b in enumerate(t) if l!=j)/(len(t)*(len(t)-1)))
    u = np.array(c)/x[0,i,3]
    assert x[0,i,5]==pytest.approx(np.sum((u-u.mean())**2),abs=1.e-14)
    assert x[0,i,7]==pytest.approx(u.sum(),abs=1.e-14)
    np.testing.assert_allclose(x[:,:,11],-g.features(z[:,:,::-1])[:,:,11],atol=1.e-14)
    np.testing.assert_allclose(x[:,:,5:],g.features(z*8.)[:,:,5:],atol=1.e-14)
    np.testing.assert_allclose(x[:,:,5:],g.features(z[:,::-1])[:,::-1,5:],atol=1.e-14)
    a = np.zeros_like(z)
    a[:,1:,0] = 1.
    a[:,0,1] = 1.
    assert g.features(a)[0,0,11]==.5


def test_coverage():
    z = np.zeros((1,17,51))
    assert not g.features(z)[:,:,2:].any()
    z[:] = 1.
    z[:,9:] = np.nan
    assert g.features(z)[0,0,2]==1
    z[:,8] = np.nan
    assert not g.features(z)[:,:,2:].any()
    z[:,:,:] = 1.
    z[:,:,1::2] = np.nan
    assert not g.features(z)[:,:,2].any()
    z[:,:,1] = 1.
    assert g.features(z)[:,:,2].all()
    z[:,:,23:] = np.nan
    assert not g.features(z)[:,:,2].any()


def test_maturity():
    names,panel,d,raw = build()
    x = g.signals(d,raw,d)[0]
    f = np.ones(x.shape[:2])
    base = dict.fromkeys(g.PARENTS,f)
    sample = proj.train(names,d,x,f*.8,np.tile(d[:,None]+1,(1,17)),base)
    with pytest.raises(ValueError,match='maturity'):
        proj.apply([sample],d[-1]+1,x,base)
    for u in proj.apply([],d[-1]+2,x,base)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in proj.apply([sample],d[-1]+2,x*0.,base)[0].values():
        np.testing.assert_array_equal(u,f)


def test_branch():
    names,panel,axis,raw = build()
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
    run.branch('full',2016,panel,axis,raw,symbols,out,buf,io.BytesIO())
    assert len(out['ledger'])==345
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert (ledger.ne(ledger[k+'R'],axis=0).sum(axis=1)==22).any()
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==12 and sum(r['active'] for r in rows)==9
    empty = run.timed_support('full',2016,panel,axis,raw*0.)
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)


def test_residual():
    rng = np.random.default_rng(640)
    x = rng.normal(size=(120,9))
    ids = np.arange(len(x))%6
    w = rng.uniform(.25,1.,size=len(x))
    def res(a):
        return proj.residual(a,ids,w,proj.means(a,ids,w)[-1],'AR')
    z = res(x)[0]
    for k in (3.,-4.):
        a = x.copy()
        a[:,3] = k*x[:,3]+.5*x[:,5]+ids
        u = res(a)[0]
        np.testing.assert_allclose(z,np.sign(k)*u,atol=1.e-12)
        r = np.exp(x[:,6])
        assert proj.solve(z,r,w)[0]==pytest.approx(np.sign(k)*proj.solve(u,r,w)[0])
    x[:,3] = ids+x[:,5]
    assert res(x) is None
    x[:,3] += rng.normal(size=len(ids))*1.e-13
    assert res(x) is None
    x[:,5] = ids
    assert res(x) is None


def test_bound():
    z = np.array([1.,-1.])
    w = np.ones(2)
    assert proj.solve(z,np.array([100.,1.]),w)==(-.5,.5,0.)
    assert proj.solve(z,np.array([1.,100.]),w)==(.5,.5,0.)
    assert proj.solve(z,w,w)==(0.,.5,0.)
    y = np.array([[1.,2.],[3.,5.],[0.,7.]])
    forecasts = dict.fromkeys(['HR','AR','DR'],np.full_like(y,2.))
    forecasts['XP'] = np.ones_like(y)
    sample = list(proj.prior.split(y,forecasts))
    for row in sample:
        assert row['sorting']==pytest.approx(0.)
        assert row['gain']==pytest.approx(.5*(2+14./3)/2.-np.log(2.))


def test_unseen():
    rng = np.random.default_rng(581)
    s = np.arange(60).astype('datetime64[D]')
    x = rng.uniform(-1.,1.,size=(60,17,14))
    x[:,:,2]=1.
    x[:,:,0]=51.
    x[:,:,3:5]=.5+abs(x[:,:,3:5])
    x[:,11,2]=0.
    f = np.ones((60,17))
    base = dict.fromkeys(g.PARENTS,f)
    sample = proj.train(list(range(17)),s,x,f*1.1,np.tile(s[:,None]+1,(1,17)),base)
    x[:,11,2]=1.
    for arr in proj.apply([sample],s[-1]+2,x,base)[0].values():
        assert (arr[:,11]==1.).all()


def test_transfer():
    a = np.zeros((2,17,14))
    a[0,[0,3,7],2] = 1.
    a[0,[0,3,7],5] = [1.,2.,3.]
    a[0,[0,3,7],10] = [1.,0.,.5]
    a[1,3,2] = 1.
    n,c = np.ones(17),np.zeros((17,9))
    u = proj.assign(a,n,c,'HR',0.)
    assert not u[1].any()
    assert list(u[0,[0,3,7]])==[1.,-1.,0.]
    assert list(proj.assign(a,n,c,'HL',0.)[0,[0,3,7]])==[-1.,0.,1.]
    v,times,days = proj.cap(u,True)
    assert times==2 and days==1
    np.testing.assert_array_equal(v,.5*u)
    n[7] = 0.
    assert not proj.assign(a,n,c,'AR',.2)[:,7].any()


def test_decompose():
    rng = np.random.default_rng(640)
    y = rng.uniform(.1,2.,size=(38,17))
    y[0]=0.
    y[1:12,3:]=0.
    x = rng.uniform(-.2,.2,size=y.shape)
    b = x-x.mean(axis=1,keepdims=True)
    pred = dict.fromkeys(('HR','AR','DR'),1./(1.+b))
    pred['XP'] = np.ones_like(y)
    rows = list(proj.split(y,pred))
    for row in rows:
        assert row['sorting']==pytest.approx(row['between_date']+row['within_date'])
        assert abs(row['mean_b'])>1.e-10
    for row in proj.split(y+1.,pred):
        assert abs(row['between_date'])<1.e-14
        assert abs(row['mean_b'])<1.e-14

def test_locked_issue():
    rng = np.random.default_rng(744)
    days = np.arange(60).astype('datetime64[D]')
    x = rng.uniform(-1.,1.,size=(60,17,14))
    x[:,:,2]=1.
    x[:,:,0]=51.
    x[:,:,3:5]=.5+abs(x[:,:,3:5])
    f = np.ones(x.shape[:2])
    base = dict.fromkeys(g.PARENTS,f)
    v = np.tile(days[:,None]+1,(1,17))
    sample = proj.train(list(range(17)),days,x,f*rng.uniform(.25,2.,f.shape),v,base)
    u = x.copy()
    u[23:]=0.
    changed = f.copy()
    changed[23:]=4.
    earlier = proj.apply([sample],days[-1]+2,x,base)[0]
    later = proj.apply([sample],days[-1]+2,u,dict.fromkeys(g.PARENTS,changed))[0]
    for k in proj.RULES:
        np.testing.assert_array_equal(earlier[k][:23],later[k][:23])

def test_singular_joint():
    t = np.array([[1.,-1.],[1.,1.]])
    u,v = proj.leverage(t,t,np.array([.5,.5]),[1.,0.])
    np.testing.assert_array_equal(u,v)
    np.testing.assert_allclose(u,2./3.)
    t[:,0] = t[:,1]
    u,v = proj.leverage(t,t,np.array([.5,.5]),[0.,0.])
    np.testing.assert_allclose(u,.6)
    np.testing.assert_allclose(v,.5)


def test_composition():
    t = np.array([[48.,0.,1.,.75,.25]])
    w = np.array([[True,True,False]])
    u = t.copy()
    u[0,0] = 24.
    a,b = proj.overlap(t,u,np.ones(1),w,w[:,::-1])
    assert b[0]==1.
    assert a[0]==pytest.approx(1./6.)
    c,d = proj.overlap(t,t,np.ones(1),w,w)
    assert c[0]==d[0]==1.


def test_trust_budget():
    b = np.array([[.4,-.1,-.3,0.]])
    a = np.array([[.25,.25,.25,0.]])
    np.testing.assert_allclose(proj.adapt(b,a)[0],b*.25)
    a[0,1] = 0.
    a[0,2] = .5
    mapper = proj.weights(np.array([[True,False,True,False]]),a,a)
    assert list(mapper['L'][0])==[.5,0.,.25,0.]
    assert abs(proj.adapt(b,a)[0].sum())<1.e-14
    a[0,0] = 0.
    assert not proj.adapt(b,a)[0].any()
    assert proj.strength(np.array([2.]))==1.
    assert proj.strength(np.array([-2.,2.]))==0.
    assert proj.strength(np.array([0.,0.]))==0.
    assert proj.strength(np.array([2.,0.]))==.5
