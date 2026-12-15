import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import hull629 as g, screen629 as run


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
    actual = g.signals(x,d)[0]
    bad = panel.copy()
    bad.loc[panel.date>=pd.Timestamp(d[9]),['rv','jump']] = [1.e6,1.e5]
    for sample in (bad,panel.loc[panel.date<pd.Timestamp(d[9])]):
        test = g.signals(g.states(sample,names),d[:10])
        np.testing.assert_array_equal(actual[:10],test[0])
    scaled = panel.copy()
    scaled[['rv','jump']] *= 100.
    np.testing.assert_allclose(g.signals(g.states(scaled,names),d)[0],actual,atol=1.e-13)


def test_hull():
    Q = g.Q
    for a,b,c in [((-1,0),(1,0),(2,0)),((0,0),(1,1),(2,3)),((3,4),(-4,1),(0,-5))]:
        points = np.array([a,b,c],dtype=object)
        points = np.vectorize(Q,otypes=[object])(points)
        assert not any(g.closest(points)[1])
    a,b = (Q(1),Q(-2)),(Q(1),Q(1))
    for points in [(a,b,b),(a,b,a),(b,a,a)]:
        w,p = g.closest(points)
        assert p==(1,0)
        with pytest.raises(ArithmeticError):
            g.verify(points,w,(0,0))
    small = Q(1,10**18)
    assert g.closest([(small,Q(0))]*3)[1]==(small,0)


def test_arithmetic():
    Q = g.Q
    x = np.array([.1,-.1,.2,0.])
    r = np.array([.3,1.e12,0.,1.])
    n = np.arange(1,5)
    assert g.exact(x,r,n)==sum(Q(u)*(Q(v)-1)/int(z) for u,v,z in zip(x,r,n))
    p = [(Q(1),Q(1)),(Q(2),Q(2)),(Q(1),Q(-2)),(Q(-5),Q(1))]
    assert g.closest(p[:1])[1]==p[0]
    assert g.closest(p[:3])[1]==(1,0)
    assert not any(g.closest(p)[1])
    assert not any(g.closest(p+p)[1])
    days = np.arange(25).astype('datetime64[D]')
    assert [len(v) for v in g.groups(days,'R')]==[12,13]
    assert np.array_equal(g.groups(days,'C')[0],np.arange(1,25,2))
    observations = np.r_[np.zeros(12),np.full(13,2.)]
    for mode in 'RCMQ':
        theta,d,a,t,rows = g.solve(g.groups(days,mode),days,np.ones(25,int),
            np.column_stack((np.ones(25),np.zeros(25))),observations,25)
        assert bool(d)==(mode in 'MQ')
        assert max(row['delta'] for row in rows)<=0.


def test_maturity():
    names,panel,axis = fixture()
    d = axis[200:280]
    x = g.signals(g.states(panel,names),d)[0]
    f = np.ones_like(x[:,:,0])
    y = 2.*f
    y[0,0] = 0.
    base = dict.fromkeys(g.PARENTS,f)
    sample = g.train(names,d,x,y,np.tile(d[:,None]+1,(1,17)),base)
    assert np.min(sample[3])==0.
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1]+1,x,base)
    out,params,certs = g.apply([sample],d[-1]+2,x,base)
    for k in g.CHANNELS:
        assert np.all(np.isfinite(out[k+'R']))
    assert len(certs)>0
    for u in g.apply([],d[-1]+2,x,base)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],d[-1]+2,x*0.,base)[0].values():
        np.testing.assert_array_equal(u,f)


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
        assert (ledger.ne(ledger[k+'R'],axis=0).sum(axis=1)==16).any()
        assert ledger[k+'M'].loc['2015Q2'].equals(ledger[k+'Q'].loc['2015Q2'])
        for suffix in 'CMQ':
            assert not ledger[k+'R'].equals(ledger[k+suffix])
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
