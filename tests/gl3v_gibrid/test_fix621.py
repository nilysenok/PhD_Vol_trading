import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import fix621 as g, screen621 as run


def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),'rv'] = 0.
    return names,x,d.to_numpy('datetime64[D]')


def test_time():
    d = np.arange('2015-01-01','2015-01-06',dtype='datetime64[D]')
    x = np.exp([0.,1.,0.,1.,2.])
    dates = d[-1]+np.array([1,2,10,11])
    a,v = g.signals(d,x,dates)
    np.testing.assert_allclose(a[:,0],[[1,1,1,1,1,-1,1],[1,1,1,0,1,1,1],
                                        [1,1,1,0,1,1,1],[0]*7])
    assert np.isnat(v[-1]).all() and (v[:,0][:-1]==d[[3,4,4]]).all()
    np.testing.assert_allclose(a,g.signals(d,x*80,dates)[0])
    for y in [x[:-1],np.r_[x[:-1],1.e8]]:
        np.testing.assert_array_equal(a[:1],g.signals(d[:len(y)],y,dates[:1])[0])
    assert not g.signals(d[:3],x[:3],dates)[0].any()


def test_sha(monkeypatch,tmp_path):
    monkeypatch.setattr(g,'ROOT',tmp_path)
    f = tmp_path/'g006/sources/s32/usd2016.csv'
    f.parent.mkdir(parents=True)
    f.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):
        g.currency(2016)
    with pytest.raises(KeyError):
        g.currency(2019)


def test_scales():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(500,8))
    x[:,1] = abs(x[:,1])*.04
    y,w = np.exp(x[:,7]/3),rng.uniform(.1,.9,len(x))
    a = g.columns(x,'VW')
    _,b,_ = g.fit(x,y,w,'VW')
    s,t,_ = g.fit(x,y,w,'VR')
    z = a/s
    for theta,pen in [(s*b,22/s**2),(t,22)]:
        residual = w*(1.-y*np.exp(-np.einsum('ij,j->i',z,theta)))
        np.testing.assert_allclose(np.sum(residual[:,None]*z,axis=0)+pen*theta,0.,atol=1.e-8)
    assert not np.allclose(t,b*s)
    x.fill(0.)
    s,t,_ = g.fit(x,y,w,'VR')
    assert not s.any() and not t.any()


def test_maturity():
    days = np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
    x = np.ones((len(days),17,8))
    f = np.ones(x.shape[:2])
    sample = g.train(['IRAO']+[str(i) for i in range(16)],days,x,f*2,
                     np.tile(days[:,None]+1,(1,17)),f)
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],days[-1]+1,x,base)
    out,rows = g.apply([sample],days[-1]+2,x,base)
    assert all(0.<a['b0']<np.log(2.) and a['gradient']<1.e-9 for a in rows)
    out,_ = g.apply([sample],days[-1]+2,x*0.,base)
    assert all(np.array_equal(a,f) for a in out.values())


def test_branch(monkeypatch):
    names,panel,axis = fixture()
    symbols = {}
    rng = np.random.default_rng(621)
    fx = np.exp(rng.normal(0.,.03,len(axis)))
    monkeypatch.setattr(g,'currency',lambda yr:(axis,fx))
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
    assert len(out['ledger'])==330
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
