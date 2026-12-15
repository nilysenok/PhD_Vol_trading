import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue634 as g, screen634 as run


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


def test_axes():
    names,panel,axis = fixture()
    d,y = run.histories(panel,names)
    xp = {1:np.ones_like(y),'jump':y*.5}
    a = g.signals(d,y,names,xp,d)
    assert a[2]['first']==a[2]['origins'] and np.all(a[0][:,:,0]<=21)
    assert np.any(a[0][:,2,0]!=a[0][:,0,0])
    for n in [1,6,40,63,len(d)-1]:
        k = n-1
        future = y.copy()
        future[k:] = 0.
        new = {h:b.copy() for h,b in xp.items()}
        for z in new.values():
            z[k:] = 0.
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
    inputs = {1:rv,'jump':np.zeros_like(rv)}
    x,t,c = g.signals(d,rv,names,inputs,d)
    assert x[2,0,0]==1 and x[22,0,0]==21 and x[23,0,1]==1
    assert t[23,0,2]==d[0] and t[23,0,3]==d[1]
    rv[9,0] = np.nan
    rv[15,1] = 0.
    a,b,n,p,o,t = g.align(d,rv,names,d)
    assert 15 not in b and 10 not in b
    assert p[23,0]==0 and p[23,1]==1
    d = np.arange(60)+np.datetime64('2015-01-15')
    names[0] = 'IRAO'
    a,b,*_ = g.align(d,rv,names,d)
    assert 5 not in b


def test_flags():
    d = np.arange(60).astype('datetime64[D]')
    names = [str(i) for i in range(17)]
    rv = np.ones((60,17))
    rv[1:3,1::2] = 2.
    rv[2,2] = 2.
    jump = np.zeros_like(rv)
    jump[2,1] = 2.
    inputs = {1:np.ones_like(rv),'jump':jump}
    x,t,c = g.signals(d,rv,names,inputs,d)
    assert list(x[3,0,2:])==[1,0,0,1,1,0]
    assert not x[:3,:,2:].any()
    assert x[3,1,4]==1
    jump[2,1] = np.nan
    with pytest.raises(ValueError,match='jump'):
        g.signals(d,rv,names,inputs,d)


def test_hierarchy():
    ids = np.array([0,0,1])
    w = np.array([.5,1.,.5])
    parts = np.array([[0.,2.,2.],[1.,0.,1.],[0.,0.,0.]])
    a,rate,group = g.population(w,ids,parts,parts[:,1]>parts[:,0])
    assert rate[0]==a[1]==.5 and group.sum()==1
    t,m = g.hierarchy(w,ids,parts,group,a)
    assert t[1,0,2]==1.
    np.testing.assert_array_equal(m[:3],[[2.,1.5,1.5],[2.,.5,.5],[2.,.5,0.]])
    np.testing.assert_array_equal(t[2,1],t[2,2])
    for k in g.CHANNELS:
        v = g.options(k,t)
        np.testing.assert_allclose(v['R']+v['C'],t[:,2,2]+t[:,1 if k=='B' else 0,2])
    for big in [False,True]:
        z = np.full(len(ids),big)
        parts = np.column_stack((~z,z,np.ones_like(z))).astype(float)
        a,rate,group = g.population(w,ids,parts,z)
        t,m = g.hierarchy(w,ids,parts,np.zeros_like(group),a)
        assert np.all(t[:,:,int(big)]==1.)


def test_maturity():
    names,panel,axis = fixture()
    d,y = run.histories(panel,names)
    f = np.ones_like(y)
    x = g.signals(d,y,names,{1:f,'jump':np.zeros_like(f)},d)[0]
    base = dict.fromkeys(g.PARENTS,f)
    v = np.tile(np.r_[d[1:],np.datetime64('NaT')][:,None],(1,17))
    labels = np.roll(y,-1,axis=0)
    args = (names,d,x,labels,v,base,d)
    sample = g.train(*args,y,y)
    with pytest.raises(ValueError,match='fact'):
        g.train(*args,y*2,y)
    with pytest.raises(ValueError,match='target'):
        g.train(names,d,x,labels,v,base,d[:-1],y,y)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1],x,base)
    for u in g.apply([],d[-1]+1,x,base)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],d[-1]+1,x*0.,base)[0].values():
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
    assert len(out['ledger'])==345
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert (ledger.ne(ledger[k+'R'],axis=0).sum(axis=1)==22).any()
    rows = run.timed_support('full',2016,panel)
    assert len(rows)==12 and sum(r['active'] for r in rows)==8
    q = next(r for r in rows if r['block']=='2015Q2' and r['h']==22)
    assert q['training_days']==39 and q['known']==0 and q['personal']>0
    with pytest.raises(ValueError,match='support'):
        run.sufficient([dict(r,available=r['active']) for r in rows])
    calendar = pd.MultiIndex.from_product([names,pd.to_datetime(axis)],names=['ticker','date'])
    full = panel.set_index(['ticker','date']).reindex(calendar).reset_index()
    full.loc[~(full.rv>0.),['rv','jump']] = [1.,0.]
    complete = run.timed_support('full',2016,full)
    assert len(complete)==12 and sum(r['active'] for r in complete)==9


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
