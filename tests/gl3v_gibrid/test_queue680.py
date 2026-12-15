import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue680 as proj, screen680 as run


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


def test_factor():
    x=np.ones((1,17,51))
    x[:,::2]*=-1.
    x[:,0]=np.nan
    x[:,1:10:2,2]=np.nan
    r,f,j,ok=proj.factors(x)
    assert not j[0,0].any()
    assert not ok[0,0].any()
    x[:,0]=.45
    u,v,k,m=proj.factors(x)
    np.testing.assert_array_equal(v[0,0],f[0,0])
    np.testing.assert_array_equal(k[0,0],j[0,0])
    assert not m[0,0,2] and m[0,0,3]
    assert not m[0,0,2]
    x[:]=0.
    z=proj.factors(np.tile(x,(23,1,1)))
    a,b=proj.estimate(*(v.transpose(1,0,2) for v in z))
    assert not a.any() and not b[:,-1].any()


def test_linear():
    rng=np.random.default_rng(42)
    f=rng.normal(size=(4,23,51))
    f[:,-1]*=3.
    r=2*f+3
    ok=np.ones_like(f,bool)
    ok[1,:11]=False
    ok[2,-1]=False
    ok[3,-1,3:8]=False
    j=f>0
    z,h=proj.estimate(r,f,j,ok)
    assert h[:,-1].tolist()==[1,0,0,1]
    np.testing.assert_allclose(h[[0,3],3:6],1.,atol=1.e-14)
    np.testing.assert_allclose(z[:,[26,38,50,31]],0.,atol=1.e-12)
    assert h[3,2]==46 and z[0,27]>0


def test_response():
    f=np.tile(np.linspace(-1.,1.,51),(4,23,1))
    r=f.copy()
    r[0,-1]*=0.
    r[1,-1]*=2.
    r[2,-1]*=-1.
    r[3,-1,15]=1.e8
    ok=np.ones_like(f,bool)
    z,h=proj.estimate(r,f,f>0,ok)
    assert z[0,26]>.1 and z[1,38]>.1 and z[2,50]>.1
    assert z[3,38]<=1/51+1.e-12 and z[3,41]>.99 and z[3,42]>1.e12
    assert z[3,39]>z[3,38]
    assert z[2,52]==pytest.approx(z[2,50])
    assert z[2,26]==pytest.approx(0.)
    assert z[0,38]==pytest.approx(0.)
    np.testing.assert_allclose(z[:,26]-z[:,38],z[:,28],atol=1.e-12)
    np.testing.assert_allclose(h[:,6],h[:,7],atol=1.e-12)
    np.testing.assert_array_equal(z[:,28],z[:,40])
    np.testing.assert_array_equal(z[:,31],z[:,55])
    np.testing.assert_allclose(h[3,11],1/51,atol=1.e-12)


def test_delete():
    rng=np.random.default_rng(47)
    f=rng.normal(size=(1,23,51))
    r=rng.normal(size=f.shape)
    ok=np.ones_like(f,bool)
    ok[0,-1,1:40]=False
    z,h=proj.estimate(r,f,f<1,ok)
    for k in range(3):
        changes=[]
        for i in np.flatnonzero(ok[0,-1]):
            use=ok.copy()
            use[0,-1,i]=False
            other=proj.estimate(r,f,f<1,use)[0]
            changes.append(abs(z[0,26+12*k]-other[0,26+12*k]))
        assert max(changes)==pytest.approx(h[0,8+3*k])


def test_window():
    names,panel,d,rv=build()
    from models_v2.gl3v.gibrid import queue636 as src
    r=src.mask(d,names,panel,rv)
    assert np.isnan(r[d==src.BREAK]).all()
    z,_,v,_=proj.extract(d,r,names,d[:25],d[0],1)
    assert not z[:23].any() and not v[:23].any()
    assert v[23,:,-1].all() and (v[23,:,0]==22).all()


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


def test_driver_horizons():
    import inspect
    for driver in (run.branch,run.timed_support):
        assert inspect.getclosurevars(driver).globals['f'].H==run.f.H
    assert tuple(run.f.H)==(1,5,22)


@pytest.mark.parametrize('channel','SVA')
def test_decision(channel):
    rows=[]
    groups=[]
    for rule in proj.PARENTS+proj.MODELS:
        for period in run.blocks(2016):
            other='S' if channel!='S' else 'A'
            value={channel+'R':.8,other+'R':.2}.get(rule,1.)
            rows.append(dict(rule=rule,h=5,branch='full',block=str(period),loss=value))
        for i in range(17):
            groups.append(dict(rule=rule,h=5,key=i,axis='ticker',branch='full',dq=value/17))
    inputs=dict(ledger=pd.DataFrame(rows),groups=pd.DataFrame(groups))
    def positive():
        return run.decision(inputs).set_index('signal').loc[channel,'passed']
    assert positive()
    for c in list(proj.PARENTS)+[channel+m for m in 'LEGUC']:
        ix=inputs['ledger'].rule==c
        inputs['ledger'].loc[ix,'loss']=.7
        assert not positive()
        inputs['ledger'].loc[ix,'loss']=1.
