import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import tetrad648 as g, paths652 as paths, queue652 as proj, screen652 as run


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
    rv = panel.pivot(index='date',columns='ticker',values='rv')[names].to_numpy(float)
    return names,panel,d,rv


def test_walks():
    a=np.random.default_rng(42).normal(size=(5,5))
    j,s,v,t=paths.links(a)
    for i,donors in enumerate(j):
        for k,r in enumerate(donors):
            alpha=a[i,i]
            b=a[i,r]
            expected=sum(a[i,l]*a[l,m]*a[m,r] for l in donors for m in donors
                         if len({l,m,r})==3)
            assert v[2,i,k]==pytest.approx(expected)
            immediate=b*alpha*alpha
            assert s[0,i,k]==pytest.approx(immediate)
            assert s[2,i,k]==pytest.approx(b*a[r,r]*(alpha+a[r,r]))
            assert t[2,i,k]==pytest.approx(sum(a[i,l]*a[l,r]*a[r,i] for l in donors))
            assert t[0,i,k]==pytest.approx(b*a[r,i]*alpha)
            assert v[4,i,k]==pytest.approx(sum(b*a[r,m]*a[m,r] for m in donors if m!=r))
    assert not paths.links(a[:3,:3])[2][2].any()


def test_mask():
    rng=np.random.default_rng(45)
    a=rng.normal(size=(17,17))
    x,y=rng.normal(size=(2,7,17))
    filled=paths.build(a,x,y,np.ones_like(x))
    np.testing.assert_allclose(filled[:,:,50],filled[:,:,55])
    np.testing.assert_allclose(filled[:,:,51],filled[:,:,55])
    empty=paths.build(a,x,y,np.zeros_like(x))
    assert not empty[:,:,50:55].any()
    order=rng.permutation(17)
    rotated=paths.build(a[order][:,order],x[:,order],y[:,order],np.ones_like(x))
    np.testing.assert_allclose(rotated[:,:,[26,38,50]],filled[:,order][:,:,[26,38,50]],atol=1.e-12)


def test_normal_equations():
    rng=np.random.default_rng(51)
    p=rng.normal(size=(340,5))
    r=np.exp(p[:,1])
    ids=np.tile(np.arange(17),20)
    mu,s,t,err=paths.fit(p,ids,list(range(5)),r,np.ones(len(p)))
    assert t[1]<0. and err<1.e-10
    z=(p-mu[ids])/s
    np.testing.assert_allclose((z.T@z+22.*np.eye(5))@t,z.T@(1.-r),atol=1.e-10)


def test_histories():
    names,panel,d,rv = build()
    z = g.histories(d,rv,names)
    assert np.isnan(z[:22]).all()
    assert z[172,4]==-1.
    assert g.mature(rv,z,5)[2]>0
    q = np.flatnonzero(d==np.datetime64('2015-01-20')).item()
    assert np.isnan(z[q,0])
    rv[q,0] = 1.e9
    np.testing.assert_array_equal(z,g.histories(d,rv,names))


def test_exposure():
    names,panel,d,rv = build()
    days = d[160:260]
    x,u,net,meta = proj.extract(d,rv,names,days,days[0],22)
    future = rv.copy()
    future[191:] = 0.
    early,_,past,_ = proj.signals(d,future,names,days[:32],days[0],22)
    np.testing.assert_array_equal(x[:32],early)
    np.testing.assert_array_equal(net,past)
    assert tuple(u[9])==(d[167],d[168])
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
    assert len(out['graph'])==4335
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
