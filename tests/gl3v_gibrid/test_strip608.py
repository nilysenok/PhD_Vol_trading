import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, strip608 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_curves():
    data = np.array([[.4,.8],[.8,1.],[1.,1.4]])
    x = f.features(np.ones(3)*10.,data,np.zeros(3))
    assert x[2]==0. and x[3]>0. and x[4]==0.
    assert not x[-5:].any()
    np.testing.assert_allclose(x,f.features(np.ones(3)*100.,data*10.,np.zeros(3)))


@pytest.mark.parametrize('bad',[4,5])
def test_mask(bad):
    frame,names,d = fixture()
    frame.loc[frame.ticker.isin(names[:bad])&frame.date.eq(d[65]),'rv'] = 0.
    grid = {t:np.ones(51)*20 for t in d}
    def trial(sub,rv):
        path = o.trajectory(sub,names,d[60])
        return f.inputs(sub,names,d[60:69],path,rv,d[60])
    x,m,dates = trial(frame,grid)
    assert not m[:3].any()
    assert m[-1,-1]==2**16-2**bad
    assert x[-1,-1,0]==(bad==4)
    assert not x[-1,0].any()
    before = frame[frame.date<pd.Timestamp(d[68])]
    changed = frame.copy()
    changed.loc[changed.date>=pd.Timestamp(d[68]),'rv'] = 2.e9
    for sub in (before,changed):
        for a,b in zip((x,m,dates),trial(sub,{t:v for t,v in grid.items() if t<d[68]})):
            np.testing.assert_array_equal(a,b)
    grid.pop(d[66])
    assert not trial(frame,grid)[1][-1].any()
    grid[d[66]] = np.ones(50)
    with pytest.raises(ValueError):
        trial(frame,grid)


@pytest.mark.parametrize('n',[21,22])
def test_clock(n):
    v = np.arange(n).astype('datetime64[D]')
    archive = [(np.zeros(n,int),v-1,v,np.ones(n)*2,np.ones((n,len(f.FIELDS))))]
    with pytest.raises(ValueError):
        f.estimate(archive,['a'],v[-1])
    q,rows = f.estimate(archive,['a'],v[-1]+1)
    assert q[0,'DR'][0]==(n>=22)
    assert rows[-1]['rank']==1

def test_full_branch_synthetic(monkeypatch):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen608
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen608,'source',lambda end:panel)
    grid = {d:np.linspace(19.,21.,51) for d in dates.to_numpy('datetime64[D]')}
    monkeypatch.setattr(o,'read',lambda end:grid)
    out = defaultdict(list)
    screen608.branch('fake',2015,BytesIO(),out)
    assert len(out['ledger'])==23*3
    assert len(out['past'])>0


def test_step24_and_break():
    frame,names,d = fixture()
    path = o.trajectory(frame,names,d[37])
    grid = {t:np.ones(51)*20 for t in d}
    x,m,_ = f.inputs(frame,names,d[[46,48,81]],path,grid,d[37])
    assert not m[0,4]&(1<<2)
    assert not m[2,4]&1
    assert not m[2,0]
    assert x[1,4,0]==1.
    sums = []
    for i,(axis,_,states,v) in enumerate(path):
        if i in (2,4):
            continue
        j = axis.searchsorted(d[48])
        sums.append([np.mean([np.exp(o.logmean(states[:,j-k],v,t+k)) for t in range(1,24)])
                     for k in (0,1)])
    a,b = np.mean(sums,axis=0)
    assert abs(x[1,4,2]-np.log(a/b))<1.e-12
