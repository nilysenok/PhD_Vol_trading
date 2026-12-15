import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, strip608 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-08-01',periods=205)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[115]))]
    return x,names,d.to_numpy('datetime64[D]')


from models_v2.gl3v.gibrid import moment615 as g,screen615 as run


@pytest.mark.parametrize("with_irao",[False,True])
def test_full_branch_synthetic(monkeypatch,with_irao):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen615
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    if with_irao:
        names[0] = 'IRAO'
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen615,'source',lambda end:panel)
    out = defaultdict(list)
    screen615.branch('full',2015,BytesIO(),out,BytesIO(),BytesIO())
    assert len(out['ledger'])==17*3
    assert len(out['features'])==6
    assert len(out['pairs'])==3
    frame = {k:pd.DataFrame(v) for k,v in out.items()}
    for key in ('ledger','groups'):
        frame[key]['block'] = frame[key]['block'].replace({'2015':'2016'})
    assert len(run.decision(frame))==9



@pytest.mark.parametrize("k",[2,6,23])
def test_time(k):
    panel,names,d = fixture()
    dates = d[100:185]
    path = o.trajectory(panel,names,d[100])
    time,x,log = g.query(panel,names,path,dates,d[100],k)
    assert np.isnat(time[0]) and time[1]==dates[0]
    assert np.isnat(time[16]) and np.isnat(time[dates==g.BREAK+1]).all()
    pairs,current,values = g.transition(panel,names,path,dates,d[100],k,x,log)
    at = dates.searchsorted(pairs)
    from models_v2.gl3v.gibrid.joint614 import snapshot
    fresh,_ = snapshot(panel,names,path,pairs,k-1)
    wrong,_ = snapshot(panel,names,path,pairs,k)
    np.testing.assert_array_equal(values[:,:,0],fresh-log[at])
    np.testing.assert_array_equal(values[:,:,7],wrong-log[at])
    assert np.max(abs(fresh-wrong))>1.e-10
    assert dates[15] not in pairs and dates[16] not in pairs and g.BREAK not in pairs
    assert dates[-1] in pairs
    bad = panel.copy()
    bad.loc[panel.date>=pd.Timestamp(d[161]),'rv'] = 1.e10
    for past in (bad,panel.loc[panel.date<pd.Timestamp(d[161])]):
        short = o.trajectory(past,names,d[100])
        partial = g.query(past,names,short,dates[:62],d[100],k)
        for t,all_dates in zip(partial,(time,x,log)):
            np.testing.assert_array_equal(t,all_dates[:62])


def test_moment():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(5,17,14))
    x = rng.normal(size=(5,17,6))
    b = rng.normal(size=6)
    for rule in ('IR','BR','MR','MC','IF','BU','Q'):
        p,t,info = g.quadratic(x,raw,rule)
        j = 7 if rule.endswith('U') else 0
        r = np.exp(raw[:,:,j]).ravel()
        d = x if rule.endswith('F') else raw[:,:,j+1:j+7]
        a = r[:,None]*d.reshape(-1,6)
        H = np.eye(len(a))
        if rule!='Q':
            z = g.instruments(x,rule).reshape(-1,3)
            gram = np.einsum('ij,ik->jk',z,z)+17*np.eye(3)
            H = np.einsum('ij,jk->ik',z,np.linalg.solve(gram,z.T))
            assert np.isfinite(H).all()
        np.testing.assert_allclose(p,np.einsum('ij,ik,kl->jl',a,H,a)/17.,atol=1.e-12)
        np.testing.assert_allclose(t,np.einsum('ij,ik,k->j',a,H,r-1.)/17.,atol=1.e-12)
        fun = g.objective(x.reshape(-1,6),r,np.ones(len(r))/17.,p,t)
        _,grad,hess = fun(b)
        for e,v in zip(np.eye(6)*1.e-5,grad):
            np.testing.assert_allclose((fun(b+e)[0]-fun(b-e)[0])/2.e-5,v,atol=1.e-7)
        assert np.linalg.eigvalsh(hess)[0]>21.99999
    np.testing.assert_array_equal(g.instruments(x,'IC')[:,0],x[:,1,:3])
    x[:,:,2]=1.e-14
    assert not g.instruments(x,'BR').any()
    x[:,:,2]=1.
    np.testing.assert_array_equal(g.instruments(x,'BR'),x[:,:,:3])
    for key in 'MIB':
        assert not g.quadratic(np.zeros_like(x),raw,key+'R')[0].any()


def test_support():
    names = [f'T{j:02}' for j in range(17)]
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,rv=1.,jump=.2))
    rows = list(run.preflight("full",2016,panel))
    assert len(rows)==12 and sum(row['available'] for row in rows)==12
    assert all(r['transitions']>r['training'] for r in rows if r['h']==22)


def test_limits():
    rows = [dict(branch=b,h=h,available=1) for b,n in [('full',3),('T2019',9)]
            for h in (1,5,22) for _ in range(n)]
    run.sufficient(rows)
    with pytest.raises(ValueError):
        run.sufficient(rows[1:])
    with pytest.raises(ValueError):
        run.sufficient(rows[:-1])


def test_stream():
    from hashlib import sha256
    v = bytes(17*14*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,14)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,14)
