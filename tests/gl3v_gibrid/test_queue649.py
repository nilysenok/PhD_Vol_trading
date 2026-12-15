import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue649 as proj, screen649 as run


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
    u = np.random.default_rng(649).random(raw.shape)
    raw[u<.12] = 0.
    raw[:80,5,:10] = np.nan
    return names,panel,d,g.mask(d,names,panel,raw)


def test_bars():
    axis = np.arange(3).astype('datetime64[D]')
    dates = pd.date_range('1970-01-02 10:00',periods=52,freq='10min')
    bars = pd.DataFrame(dict(timestamp=dates,open=10.,close=9.))
    a = g.matrix(axis,bars)
    np.testing.assert_array_equal(a[1],np.log(.9))
    assert np.isnan(a[[0,2]]).all()
    with pytest.raises(ValueError):
        g.matrix(axis,pd.concat([bars,bars]))


def test_mask():
    rng = np.random.default_rng(10)
    x,y = rng.normal(size=(2,4,3,11))
    left,right = rng.random(size=(2,4,11))>.3
    w = rng.normal(size=(3,11,11))
    w[:,np.arange(11),np.arange(11)] = 0.
    counts,z = proj.action(x,y,left,right,w)
    a = left[:,None,:]&right[:,:,None]
    a[:,np.arange(11),np.arange(11)] = False
    b = a.swapaxes(-1,-2)
    np.testing.assert_array_equal(counts[:,:,2],(a&b).sum(axis=-1))
    x -= x.mean(axis=2,keepdims=True)
    y -= y.mean(axis=2,keepdims=True)
    v = np.zeros_like(z)
    for i in range(11):
        donors = [j for j in range(11) if i!=j]
        for j,j2 in zip(donors,donors[1:]+donors[:1]):
            u = w[:,i,j]
            g = a[:,i,j,None]
            h = b[:,i,j,None]
            p,q = x[:,:,j]*y[:,:,i],x[:,:,i]*y[:,:,j]
            v[:,i] += np.stack([u*(p-q),w[:,i,j2]*(p-q),u*(g&h)*(p-q),
                       u*(g*p-h*q),u*(h*p-g*q),u*(p+q)],axis=-1)
            np.testing.assert_allclose((g*p-h*q)-(h*p-g*q),
                         (g.astype(float)-h)*(p+q),atol=1.e-14)
            np.testing.assert_array_equal((g&h)*(p-q),(h&g)*(p-q))
    np.testing.assert_allclose(v,z,atol=1.e-13)
    zero = proj.action(x,y,left,right,np.ones_like(w)-np.eye(11))[1]
    np.testing.assert_allclose(zero[...,0],0.,atol=1.e-13)


def test_partial():
    _,_,_,raw = build()
    net = proj.graph(raw[:90])
    x = raw[100:101].copy()
    x[:,:,2:] = np.nan
    x[:,6:14] = np.nan
    ids = np.r_[0:6,14:17]
    prev = x.copy()
    prev[0,3,0] = 0.
    prev[0,8,1] = np.nan
    f = proj.pack24(proj.evaluate(net,x,prev))
    assert f[0,1,1]==8 and f[0,1,2]==7 and f[0,3,3]==0
    assert not f[0,6].any()
    z = proj.transform(x)
    w = net[:3,ids][:,:,ids]
    a = proj.action(z[:,:,:,0][:,:,ids],z[:,:,:,1][:,:,ids],prev[:,ids,0]!=0.,
                    prev[:,ids,1]!=0.,w)[1]
    np.testing.assert_allclose(f[0,ids,5:23],a.reshape(9,18)/8.,atol=1.e-14)
    x[:,0,0] = np.nan
    assert not proj.evaluate(net,x,prev).any()


def test_exposure():
    names,panel,d,raw = build()
    days = d[160:260]
    x,u,net = run.extract(d,raw,days,days[0])
    future = raw.copy()
    future[191:] = 0.
    early,_,past = proj.signals(d,future,days[:32],days[0])
    np.testing.assert_array_equal(x[:32],early)
    np.testing.assert_array_equal(net,past)
    assert u[9,0]==d[168] and u[9,1]==d[167]
    y,v = run.p.labels(panel,days,names,22)
    f = np.ones_like(y)
    sample = proj.sample(names,days,x,y,v,f)
    base = dict.fromkeys(proj.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        proj.apply([sample],days[-1],x,base)
    for z in proj.apply([],days[0],x,base)[0].values():
        np.testing.assert_array_equal(z,f)


def test_branch():
    names,panel,axis,raw = build()
    for i in range(0,16,2):
        raw[i:i+10,i:i+2,:4] = np.nan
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
    for k in proj.CHANNELS:
        assert (ledger[k+'R']!=ledger['XP']).any()
    assert len(out['graph'])==680
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,np.full_like(raw,np.nan))
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
