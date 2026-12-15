import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue686 as proj, screen686 as run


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
    axis,labels,q,has=proj.prior.matrix(panel)
    assert names==labels
    return names,panel,axis,(q,has)


def test_laws():
    rng=np.random.default_rng(42)
    d=rng.random((64,3))
    x=rng.random((64,3))
    with pytest.raises(ArithmeticError,match='shape'):
        proj.integrate(x,d,x)
    d[:,0]*=2.
    d[:,1]=np.maximum(d[:,0]-1.,0.)
    y=rng.random(64)
    g=rng.random((64,3))
    r=2*np.arange(64)/63.-1.
    base=proj.augment(d,g,d.mean(0),g.mean(0),r)
    original=[(x,d,y)]*17
    fits=proj.coefficients(original,[(x,base,y)]*17)
    z=proj.values(x,d[:,2],g,original[0],base,fits,0)
    assert np.isfinite(z).all() and (abs(z[:,2,0]-z[:,2,1])>1.e-6).any()
    for k in [2,5]:
        np.testing.assert_array_equal(z[:,0,k],z[:,2,k])


def test_swap():
    p,m=np.random.default_rng(42).dirichlet(np.ones(22),size=(2,10))
    a=proj.states(p,m)
    direct=sum(p[:,j]*m[:,k]*np.sign(k-j) for j in range(22) for k in range(22))
    np.testing.assert_allclose(a[:,1],direct,atol=1.e-14)
    np.testing.assert_allclose(a[:,0],2*np.minimum(p,m).sum(1)-1,atol=1.e-14)
    np.testing.assert_allclose(a*[1,-1,1],proj.states(p[:,::-1],m[:,::-1]),atol=1.e-14)
    np.testing.assert_allclose(a*[1,-1,-1],proj.states(m,p),atol=1.e-14)
    np.testing.assert_allclose(proj.states(p,p),np.tile([1,0,0],(10,1)),atol=1.e-14)
    np.testing.assert_allclose(proj.states(np.eye(22)[0],np.eye(22)[-1]),[-1,1,0])


def test_donors():
    q=np.arange(1.,375.).reshape(22,17)
    a=proj.phases(q)
    q[:,0]*=128.
    np.testing.assert_array_equal(a,proj.phases(q))
    q[2,1:9]=np.nan
    assert np.isfinite(proj.phases(q)[22,0]).all()
    q[2,9]=np.nan
    assert np.isnan(proj.phases(q)[22,0]).all()


def test_shape():
    x=np.repeat([[0.,0.,0.],[1.,1.,1.]],2,axis=0)
    d=np.array([[.4,0.],[1.6,.6],[.9,0.],[1.1,.1]])
    mu,tau,f=proj.integrate(x,d,x[[0,2]])
    np.testing.assert_allclose(mu,1.)
    np.testing.assert_allclose(f[0],f[1])
    assert tau[0]>tau[1]


def test_pool():
    rng=np.random.default_rng(104)
    d=rng.random((90,3))
    inputs=[(None,d,d[:,0]*i) for i in range(17)]
    common,slopes=proj.estimate(inputs,[0,1],True)
    _,naive=proj.estimate(inputs,[0,1],False)
    H=(d[:,:2]-d[:,:2].mean(0)).T@(d[:,:2]-d[:,:2].mean(0))
    np.testing.assert_allclose((H+22*np.eye(2))@(slopes[7]-naive[7]),22*common)
    assert np.linalg.norm(slopes[0])>0.


def test_eligibility():
    names,panel,d,(q,has)=build()
    assert np.isnan(q[d==proj.BREAK,0]).all() and has[d==proj.BREAK,0].all()
    assert not has[168,names.index('T01')]
    index=np.arange(172,187)
    r,net,ok=proj.raw_features(q,has,160,index,5)
    assert ok and not r[:,names.index('T01')].any()
    assert np.isnan(proj.prior.states(q)[1][:,2,2]).all()
    x,_,flag=proj.raw_features(np.ones_like(q),has,160,index,5)
    assert not flag and not x.any()
    with pytest.raises(ValueError):
        proj.raw_features(q,has,176,index,5)


def test_exposure():
    names,panel,d,rv=build()
    days=d[220:260]
    x,u,net,meta=proj.extract(d,rv,names,days,days[0],22)
    future=[v.copy() for v in rv]
    future[0][251:]=1.
    future[1][251:]=False
    early=proj.extract(d,future,names,days[:32],days[0],22)[0]
    np.testing.assert_array_equal(x[:32],early)
    assert u[9]==d[228]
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
    assert len(out['graph'])==5*17*3
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,(np.full_like(raw[0],np.nan),raw[1]))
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
            other='A' if channel!='A' else 'S'
            value={channel+'R':.8,other+'R':.2}.get(rule,1.)
            rows.append(dict(rule=rule,h=5,branch='full',block=str(period),loss=value))
        for i in range(17):
            groups.append(dict(rule=rule,h=5,key=i,axis='ticker',branch='full',dq=value/17))
    inputs=dict(ledger=pd.DataFrame(rows),groups=pd.DataFrame(groups))
    def positive():
        return run.decision(inputs).set_index('signal').loc[channel,'passed']
    assert positive()
    for c in (['SR'] if channel=='V' else [])+list(proj.PARENTS)+[channel+m for m in 'LEGUC']:
        ix=inputs['ledger'].rule==c
        inputs['ledger'].loc[ix,'loss']=.7
        assert not positive()
        inputs['ledger'].loc[ix,'loss']=1.
