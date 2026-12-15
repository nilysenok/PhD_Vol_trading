import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue656 as proj, screen656 as run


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
    names,panel,d=fixture()
    rng=np.random.default_rng(59)
    raw=rng.normal(size=(len(d),17,51))
    raw[rng.random(raw.shape)<.05]=np.nan
    return names,panel,d,raw


def test_peak():
    x=np.ones((1,17,51))
    _,_,peak=proj.marks(x)
    assert peak[:,:,:13].all() and not peak[:,:,13:].any()
    x[:]=0.
    data,info=proj.measure(x)
    assert not data[:,:,26:32].any()
    assert (info[:,:,4]==16*48).all()
    assert (info[:,:,2]==0).all()
    x[:]=np.nan
    x[:,:,:2]=0.
    x[:,:,16:18]=.4
    _,b=proj.measure(x)
    assert not b[:,:,4].any()


def test_permutations():
    import itertools
    a=np.array([1.,0.,1.,0.,-1.])
    b=np.array([0.,-1.,1.,1.,0.])
    x=np.zeros((1,17,5))
    x[0,0]=a
    x[0,1]=b
    mask=np.ones_like(x,dtype=bool)
    mask[0,0,1]=False
    m,values=proj.segment([x],[x],mask)
    sa,sb,p,fake=values[0,0,1,0]
    assert m[0,0,1]==4
    aa,bb=a[mask[0,0]],b[mask[0,0]]
    assert p==sum(aa*bb)
    assert fake==sum(aa*np.roll(bb,-1))
    assert np.mean([sum(aa*perm) for perm in itertools.permutations(bb)])==pytest.approx(sa*sb/4.)


def test_symmetry():
    _,_,_,raw=build()
    x=raw[:4]
    y,v=proj.measure(x)
    z,w=proj.measure(x[:,::-1])
    np.testing.assert_allclose(y,z[:,::-1],atol=1.e-12)
    np.testing.assert_array_equal(v,w[:,::-1])
    np.testing.assert_allclose(y[:,:,26]+y[:,:,30],y[:,:,28],atol=1.e-12)


def test_exposure():
    names,panel,d,rv = build()
    days = d[160:260]
    x,u,net,meta = proj.extract(d,rv,names,days,days[0],22)
    future = rv.copy()
    future[191:] = 0.
    early,_,past,_ = proj.signals(d,future,names,days[:32],days[0],22)
    np.testing.assert_array_equal(x[:32],early)
    np.testing.assert_array_equal(net[:32],past)
    assert u[9]==d[168]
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
    assert len(out['graph'])==len(out['dates'])*17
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
