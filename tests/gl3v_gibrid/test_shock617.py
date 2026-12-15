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


from models_v2.gl3v.gibrid import shock617 as g,screen617 as run


@pytest.mark.parametrize("with_irao",[False,True])
def test_full_branch_synthetic(monkeypatch,with_irao):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen617
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    if with_irao:
        names[0] = 'IRAO'
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen617,'source',lambda end:panel)
    out = defaultdict(list)
    screen617.branch('full',2015,BytesIO(),out,BytesIO(),BytesIO())
    assert len(out['ledger'])==15*3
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



def test_scenarios():
    v = np.datetime64('2014-12-01')+np.array([0,0,1,1,1,2])
    names = np.array([0,2,0,1,2,1])
    e = np.array([3.,1.,4.,4.,2.,1.])
    u = np.array([[1.,-2.],[-1.,2.],[3.,1.],[-1.,-2.],[1.,1.],[2.,-3.]])
    r = g.shocks(v,names,e,u)
    assert (r['exceed'],r['shared'],r['solo'],r['events'])==(6,5,2,3)
    c = np.array([1.,1.,4.,4.,2.,0.])
    for k in range(2):
        a,b = c*u[:,k],(e-c)*u[:,k]
        base = (a+b).sum()
        assert base==r['raw'][k]
        assert min((a*z+b).sum() for z in (0.,2.))==base-abs(r['common'][k])
        assert min([base]+[(a+b)[v!=s].sum() for s in v])==base-r['high'][k]
        delta = -b/np.linalg.norm(b)
        assert np.isclose((a+(1.+delta)*b).sum(),base-np.sqrt(r['squares'][k]))
    with pytest.raises(ValueError):
        g.shocks(v,np.zeros_like(names),e,u)
    z = g.shocks(v,names,e*0.,u)
    assert all(not np.any(q) for q in z.values())


def test_prior_and_distinct():
    rng = np.random.default_rng(617)
    s = np.arange('2015-01-02','2015-02-01',dtype='datetime64[D]')
    names = [str(i) for i in range(17)]
    x = rng.normal(size=(len(s),17,7))
    x[:,:,0] = 1.
    xp = np.ones(x.shape[:2])
    b = xp*1.1
    # Personal holidays shift a label to the same date as another origin.
    tp = s[:,None]+1+(np.arange(17)%2)
    y = rng.uniform(.25,2.,size=xp.shape)
    y[5,0],y[4,1],y[5,3],y[15,5] = 8.,7.,6.,10.
    coef = np.full(6,.05)
    f,_ = g.issue(x,xp,b,coef,g.state([],s[0])[0],names)
    def data(n):
        return g.saving(s[:n],x[:n],y[:n],tp[:n],{k:a[:n] for k,a in f.items()},names)[0]
    assert not g.state([data(21)],s[24])[0]['P'].any()
    w,row = g.state([data(22)],s[24])
    assert (w['P']==.5).all()
    assert (row['events'],row['shared'],row['solo'])==(3,2,3)
    with pytest.raises(ValueError):
        g.state([data(22)],s[23])
    y[22:,:] = 1.e8
    for key,k in g.state([data(22)],s[24])[0].items():
        np.testing.assert_array_equal(k,w[key])
    pred,_ = g.issue(x[24:],xp[24:],b[24:],coef,w,names)
    controls = dict(w,XP=[0.,0.],M=[1.,0.],I=[0.,1.],T=[1.,1.])
    for k in ['CR','LR','DR']:
        for a,p in controls.items():
            if k!=a:
                assert np.max(abs(w[k]-p))>1.e-9
        for a,p in pred.items():
            if k!=a:
                assert np.max(abs(pred[k]-p))>1.e-9


def test_support():
    names = [f'T{j:02}' for j in range(17)]
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,rv=1.,jump=.2))
    rows = list(run.preflight("full",2016,panel))
    second = run.second(rows)
    assert sum(r['ok'] for r in second)==9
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
