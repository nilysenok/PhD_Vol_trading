import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import load623 as g, screen623 as run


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


def test_delete():
    rng = np.random.default_rng(623)
    totals = rng.normal(size=(28,17,3,2))
    totals[...,1] **= 2.
    for ids in [np.arange(28)//5,np.arange(28)%6]:
        mats = np.stack([g.slopes(totals[ids!=i].sum(axis=0)) for i in range(-1,6)])
        expected = np.where(mats.min(axis=0)>0,mats.min(axis=0),np.minimum(mats.max(axis=0),0.))
        assert np.any(expected==0)
        np.testing.assert_allclose(g.shrink(totals,ids),expected-expected.mean(axis=0),atol=1.e-14)
    v = g.matrices(totals)
    rev = g.matrices(totals[::-1])
    np.testing.assert_allclose(v['TR'],rev['TK'],atol=1.e-14)


def test_extrapolation():
    box,ray = g.bound(np.array([[0.,2.,.5],[0.,.6,.7]]),np.array([0.,1.,1.]))
    np.testing.assert_array_equal(box,[[0.,1.,.5],[0.,.6,.7]])
    np.testing.assert_array_equal(ray,[[0.,1.,.25],[0.,.6,.7]])


def test_vintage():
    names = [str(i) for i in range(17)]
    days = np.arange('2015-05-01','2015-08-03',dtype='datetime64[D]')
    rng = np.random.default_rng(623)
    x = np.repeat(rng.normal(size=(len(days),1,8)),17,axis=1)
    x[:,:,0] = 1.
    y = rng.random((len(days),17))
    f = np.ones_like(y)
    args = names,days,x,y,np.tile(days[:,None]+1,(1,17)),f
    with pytest.raises(ValueError):
        g.train(*args,days-1)
    sample = g.train(*args,days-2-np.arange(len(days))%2)
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],days[-1]+1,x,base,names)
    out,*prior = g.apply([sample],days[-1]+2,x,base,names)
    assert prior[-1][0]['m']==(len(days)+1)//2
    for other in [x[:5].copy(),x.copy()]:
        other[5:,:,1:] += 1.
        check = g.apply([sample],days[-1]+2,other,dict.fromkeys(g.PARENTS,f[:len(other)]),names)
        for k in out:
            np.testing.assert_array_equal(check[0][k][:5],out[k][:5])
        assert list(check[1:5])==prior[:4]
    for u in g.apply([],days[-1]+2,x,base,names)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],days[-1]+2,x*0.,base,names)[0].values():
        np.testing.assert_array_equal(u,f)


def test_branch(monkeypatch):
    names,panel,axis = fixture()
    symbols = {}
    rng = np.random.default_rng(621)
    fx = np.exp(rng.normal(0.,.03,len(axis)))
    fx[-20] *= 2.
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
    assert len(out['ledger'])==315
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert ledger.loc[('2016',1)].eq(ledger.loc[('2016',1),k+'R']).sum()==1
    assert max(a['outside'] for a in out['envelope'])>0
    n = len(dates)
    mat = np.frombuffer(buf.getvalue(),dtype='<f8')[-3*21*n*17:].reshape(3,21,n,17)[0]
    for ch in g.CHANNELS:
        z = np.log(mat[g.RULES.index(ch+'R')]/mat[7])
        np.testing.assert_allclose(np.roll(z,-1,axis=1),np.log(mat[g.RULES.index(ch+'C')]/mat[7]),atol=1.e-13)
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
