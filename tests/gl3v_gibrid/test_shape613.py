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


from models_v2.gl3v.gibrid import shape613 as g,screen613 as run


@pytest.mark.parametrize("with_irao",[False,True])
def test_full_branch_synthetic(monkeypatch,with_irao):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen613
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    if with_irao:
        names[0] = 'IRAO'
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen613,'source',lambda end:panel)
    out = defaultdict(list)
    screen613.branch('full',2015,BytesIO(),out,BytesIO())
    assert len(out['ledger'])==20*3
    assert len(out['features'])==6
    frame = {k:pd.DataFrame(v) for k,v in out.items()}
    for key in ('ledger','groups'):
        frame[key]['block'] = frame[key]['block'].replace({'2015':'2016'})
    assert len(run.decision(frame))==9



def test_physical():
    panel,names,d = fixture()
    dates = d[100:185]
    def trial(x):
        path = o.trajectory(x,names,d[100])
        return g.window(x,names,dates,d[100],path)
    x,b = trial(panel)
    assert not x[:6].any() and x[6,:,0].all()
    np.testing.assert_array_equal(b[6],d[[100,105]])
    assert not x[16:22].any()
    assert x[22,:,0].all()
    assert not x[(dates>g.BREAK)&(dates<=g.BREAK+6)].any()
    bad = panel.copy()
    bad.loc[panel.date>=pd.Timestamp(d[161]),'rv'] = 1.e10
    for other in (bad,panel.loc[panel.date<pd.Timestamp(d[161])]):
        past = other
        short = o.trajectory(past,names,d[100])
        a,t = g.window(past,names,dates[:62],d[100],short)
        np.testing.assert_array_equal(a,x[:62])
        np.testing.assert_array_equal(t,b[:62])
    z = g.expand(x)
    for rule in g.RULES[2:]:
        np.testing.assert_allclose(g.columns(z[12],rule).sum(axis=0),0.,atol=3.e-15)


def test_shape():
    x = np.array([[0,0,0,0,0],[1,1,1,1,1],[1,-2,1,-.5,.25],[-3,1,1,0,0.]])[:,:,None]
    n,p,q = g.shape(x)
    np.testing.assert_array_equal(n[:,0],[0.,1.,.25,0.])
    np.testing.assert_array_equal(p[:,0],[0.,1.,-.25/4.75,-.2])
    np.testing.assert_array_equal(q[:,0],[0.,0.,1.25,-2.])
    y = np.diff(np.full((3,6,17),2.3),axis=1)
    assert not np.asarray(g.shape(y)).any()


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
