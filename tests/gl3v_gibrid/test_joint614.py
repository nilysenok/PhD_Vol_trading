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


from models_v2.gl3v.gibrid import joint614 as g,screen614 as run


@pytest.mark.parametrize("with_irao",[False,True])
def test_full_branch_synthetic(monkeypatch,with_irao):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen614
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    if with_irao:
        names[0] = 'IRAO'
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen614,'source',lambda end:panel)
    out = defaultdict(list)
    screen614.branch('full',2015,BytesIO(),out,BytesIO(),BytesIO())
    assert len(out['ledger'])==18*3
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
    fresh,_ = g.snapshot(panel,names,path,pairs,k-1)
    wrong,_ = g.snapshot(panel,names,path,pairs,k)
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


def test_identity():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(11,17,14))
    x = rng.normal(size=(11,17,6))
    b = rng.normal(size=6)
    np.testing.assert_allclose(g.project(raw,'M')+g.project(raw,'I'),raw,atol=1.e-15)
    f = np.exp(x@b)
    new = np.exp(raw[:,:,0]+(x-raw[:,:,1:7])@b)
    np.testing.assert_allclose(g.consistency(raw,b),np.mean(new/f-np.log(new/f)-1))
    for group in g.CHANNELS:
        d,y,w = g.auxiliary(x,raw,group+'Z')
        assert (y==1.).all() and d.shape==(187,6)
        np.testing.assert_allclose(w.sum(),11.)
        np.testing.assert_allclose(g.auxiliary(x,raw,group+'F')[0],g.project(x,group).reshape(-1,6))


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
