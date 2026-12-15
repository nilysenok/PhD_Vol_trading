import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import load622 as g, screen622 as run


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


def test_scale_and_scores():
    x = np.arange(60.).reshape(-1,3)
    x[:,1] = .123
    w = np.linspace(.1,2.,len(x))
    mu,sd = g.scales(x,w)
    z = g.standard(x,mu,sd)
    np.testing.assert_array_equal(z[:,2],0.)
    np.testing.assert_allclose(np.average(z[:,1:],weights=w,axis=0),0.,atol=1.e-13)
    np.testing.assert_allclose(np.average(z**2,weights=w,axis=0),[1.,1.,0.,1.])
    r = np.array([0.,.3,1.,2.,4.])
    np.testing.assert_allclose(g.component(r,'V')+g.component(r,'R'),g.component(r,'D'))
    score,info,a = g.load(r,r,r-1,np.arange(5),np.array([0,0,1,1,1]))
    np.testing.assert_allclose(score[:2],[0.,.045])
    np.testing.assert_allclose(info[:2],[0.,.027])
    assert abs(a.sum())<1.e-12


def test_identical():
    from models_v2.gl3v.gibrid.fix621 import HASH
    assert set(HASH)=={2016,2018}
    names = [str(i) for i in range(17)]
    d = np.arange('2015-05-01','2015-06-01',dtype='datetime64[D]')
    rng = np.random.default_rng(625)
    x = np.repeat(rng.normal(size=(len(d),1,8)),17,axis=1)
    x[:,:,0] = 1.
    y = np.repeat(rng.random((len(d),1)),17,axis=1)
    f = np.ones_like(y)
    sample = g.train(names,d,x,y,np.tile(d[:,None]+1,(1,17)),f)
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1]+1,x,base,names)
    out,params,scale,personal = g.apply([sample],d[-1]+2,x,base,names)
    assert max(abs(p['a']) for p in personal)<1.e-12
    for r in g.MODELS[2:]:
        np.testing.assert_allclose(out[r],out['G'],atol=1.e-13)
    bad = x.copy()
    bad[5:,:,1:] += 1.
    short = {k:v[:5] for k,v in base.items()}
    for query,inputs in [(bad,base),(x[:5],short)]:
        check = g.apply([sample],d[-1]+2,query,inputs,names)
        assert check[1:]==(params,scale,personal)
        for k in out:
            np.testing.assert_array_equal(check[0][k][:5],out[k][:5])
    for u in g.apply([],d[-1]+2,x,base,names)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],d[-1]+2,x*0.,base,names)[0].values():
        np.testing.assert_array_equal(u,f)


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
    assert len(out['ledger'])==300
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert ledger.loc[('2016',1)].eq(ledger.loc[('2016',1),k+'R']).sum()==1
    assert ledger.VK.equals(ledger.DK)
    frame = pd.DataFrame(out['personal'])
    p = frame.query("block=='2016' and h==1 and rule=='VR'").a.to_numpy()
    a = frame.query("block=='2016' and h==1 and rule=='F'").a.to_numpy()
    assert abs(p.sum())+abs(a.sum())<1.e-12
    n = len(dates)
    mat = np.frombuffer(buf.getvalue(),dtype='<f8')[-3*20*n*17:].reshape(3,20,n,17)[0]
    z = np.log(mat[g.RULES.index('VR')]/mat[g.RULES.index('F')])
    np.testing.assert_allclose(np.roll(z,-1,axis=1),np.log(mat[g.RULES.index('VC')]/mat[7]),atol=1.e-13)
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
