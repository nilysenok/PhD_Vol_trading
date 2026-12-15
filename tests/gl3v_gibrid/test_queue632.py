import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue632 as g, screen632 as run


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
    d,y = run.histories(panel,names)
    xp = {h:np.ones_like(y) for h in (1,5)}
    a = g.signals(d,y,names,xp,d)
    assert a[2]['first']==a[2]['origins'] and np.all(a[0][:,:,0]<=21)
    assert np.any(a[0][:,2,0]!=a[0][:,0,0])
    for n in [1,6,40,63,len(d)-1]:
        k = n-1
        future = y.copy()
        future[k:] = 0.
        new = {h:b.copy() for h,b in xp.items()}
        for z in new.values():
            z[k:] = 100.
        for sample in [g.signals(d,future,names,new,d[:n]),
                       g.signals(d[:k],y[:k],names,{h:b[:k] for h,b in xp.items()},d[:n])]:
            np.testing.assert_array_equal(a[0][:n],sample[0])
            np.testing.assert_array_equal(a[1][:n],sample[1])
    scaled = g.signals(d,y*2,names,{k:v*2 for k,v in xp.items()},d)
    np.testing.assert_array_equal(a[0],scaled[0])


def test_queue():
    d = np.arange(60).astype('datetime64[D]')
    names = [str(i) for i in range(17)]
    rv = np.ones((60,17))
    inputs = {1:rv,5:rv}
    x,t,c = g.signals(d,rv,names,inputs,d)
    assert not x[:2,:,0].any()
    assert x[2,0,0]==1 and x[22,0,0]==21 and x[23,0,1]==1
    assert x[2,0,2]==0 and x[3,0,2]>0
    assert t[23,0,2]==d[0] and t[23,0,3]==d[1]
    assert not x[:24,:,15:].any()
    rv[9,0] = np.nan
    rv[15,1] = 0.
    a,b,n,p,o,t = g.align(d,rv,names,d)
    assert 15 not in b and 10 not in b
    assert p[23,0]==0 and p[23,1]==1
    d = np.arange(60)+np.datetime64('2015-01-15')
    names[0] = 'IRAO'
    a,b,*_ = g.align(d,rv,names,d)
    assert 5 not in b


def test_overlap():
    y = np.array([.25,1.,1.5,2.,4.,1.])
    f = np.ones(6)
    a = np.r_[np.full(5,2.),1.]
    v,e,z,err = g.elements(y,f,a)
    w,_,_,_ = g.elements(y,a,f)
    np.testing.assert_array_equal(v[0],w[0])
    np.testing.assert_array_equal(v[2],-w[2])
    np.testing.assert_array_equal(v[2],[0.,0.,-1.,-1.,0.,0.])
    assert np.all(v[0][1:4]==0.) and v[0][0]<0. and v[0][4]>0.
    assert v[1][-1]==0. and not e[0][-1]
    d = np.arange(60).astype('datetime64[D]')
    axes = list(range(17))
    rv = np.exp(np.random.default_rng(632).normal(size=(60,17)))
    xp = {1:np.ones_like(rv),5:np.ones_like(rv)*2}
    from models_v2.gl3v.gibrid import queue631
    base = queue631.signals(d,rv,axes,xp,d)[0]
    x = g.signals(d,rv,axes,xp,d)[0]
    np.testing.assert_allclose(x[:,:,18:],base[:,:,[3,13,9]],atol=1.e-13)
    with pytest.raises(ValueError):
        g.signals(d,rv,axes,{1:xp[1],5:xp[5][:-1]},d)
    flip = np.zeros((2,17))
    flip[:,1:9] = 1.
    table = g.aggregate((flip,flip,flip))
    assert table[-1,0,4]==.25 and table[-1,0,5]==.1875


def test_maturity():
    names,panel,axis = fixture()
    d,y = run.histories(panel,names)
    f = np.ones_like(y)
    x = g.signals(d,y,names,{1:f,5:f},d)[0]
    base = dict.fromkeys(g.PARENTS,f)
    sample = g.train(names,d,x,y,np.tile(d[:,None]+1,(1,17)),base)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1]+1,x,base)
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
    assert len(out['ledger'])==405
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert (ledger.ne(ledger[k+'R'],axis=0).sum(axis=1)==26).any()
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
