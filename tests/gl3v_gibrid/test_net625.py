import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import net625 as g, screen625 as run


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
    from models_v2.gl3v.gibrid.net624 import summary
    m,z,c = summary(a,b,w)
    for i in range(17):
        ix = [k for k in range(17) if k!=i]
        for k,r in enumerate([a,b,(a-a[:,i,None])**2]):
            weights = w[k,i,ix]
            np.testing.assert_allclose(m[:,i,k]+z[:,i,k],(r[:,ix]*weights).sum(axis=1),atol=1.e-13)
            np.testing.assert_allclose(m[:,i,k]+c[:,i,k],(r[:,ix]*np.roll(weights,1)).sum(axis=1),atol=1.e-13)
            assert np.isclose(np.sum(weights**2),np.sum(np.roll(weights,1)**2))


def test_gradient_and_mass():
    names,panel,axis = fixture()
    w = g.graph(g.states(panel,names),axis[401],22)[0][0]
    rng = np.random.default_rng(625)
    H = rng.uniform(2,150,17)
    S = rng.normal(size=17)
    S[0] = H[0] = 0.
    z = g.transfer(w,S,H)
    np.testing.assert_allclose(z['I']*(22+H),S)
    np.testing.assert_allclose(z['O']*(22+H.sum()),S.sum())
    for i in range(17):
        ix = np.delete(np.arange(17),i)
        own = z['I'][ix]
        for k,m in [('C',np.roll(w[i,ix],1)),('R',w[i,ix]),
                    ('D',w[ix,i]/w[ix,i].sum()),('M',np.full(16,1/16))]:
            prior = (m*own).sum()
            assert np.isclose(z[k][i]*(22+H[i]),S[i]+22*prior)
            if i==0:
                assert np.isclose(z[k][i],prior)
    H[1] = 1.e15
    a = g.transfer(w,S,H)
    assert abs(a['R'][1]-a['I'][1])<1.e-13


def test_maturity_and_own():
    names,panel,axis = fixture()
    d = axis[200:280]
    w = g.graph(g.states(panel,names),axis[200],5)[0]
    x = np.ones((len(d),17,16))
    y = np.ones_like(x[:,:,0])*2.
    f = np.ones_like(y)
    v = np.tile(d[:,None]+1,(1,17))
    sample = g.train(names,d,x,y,v,f)
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1]+1,x,base,w,names)
    out,params,scales,loads = g.apply([sample],d[-1]+2,x,base,w,names)
    assert all(v['sd']==0. for v in scales+loads)
    for k in g.MODELS[2:]:
        np.testing.assert_array_equal(out[k],f)
    rng = np.random.default_rng(625)
    x[:,:,1:] = rng.normal(size=x[:,:,1:].shape)
    sample = g.train(names,d,x,abs(x[:,:,2]),v,f)
    out = g.apply([sample],d[-1]+2,x,base,w,names)[0]
    later = x.copy()
    later[:,1:,1:] *= 2.
    later[:,0,4:] *= 3.
    chk = g.apply([sample],d[-1]+2,later,base,w,names)[0]
    for k in g.MODELS[2:]:
        np.testing.assert_array_equal(out[k][:,0],chk[k][:,0])
    for u in g.apply([],d[-1]+2,x,base,w,names)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],d[-1]+2,x*0.,base,w,names)[0].values():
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
    assert len(out['ledger'])==375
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
