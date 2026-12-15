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


def test_full_branch_synthetic(monkeypatch):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen609
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen609,'source',lambda end:panel)
    grid = {d:np.linspace(19.,21.,51) for d in dates.to_numpy('datetime64[D]')}
    monkeypatch.setattr(o,'read',lambda end:grid)
    out = defaultdict(list)
    screen609.branch('fake',2015,BytesIO(),out)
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

from models_v2.gl3v.gibrid import trust609 as t,screen609


def sample(n):
    v = np.repeat(np.arange(n),17).astype('datetime64[D]')
    who = np.tile(np.arange(17),n)
    s = v-1-(who%2)
    y = (np.arange(len(v))%7+1)*.25
    x = np.ones((len(v),10))
    return who,s,v,y,x


@pytest.mark.parametrize('n',[21,22])
def test_profile(n):
    a = sample(n)
    raw,v,score = t.profile([a],a[2][-1]+1)
    assert len(v)==n
    assert (score!=0).any()==(n==22)
    with pytest.raises(ValueError):
        t.profile([a],a[2][-1])
    who,s,days,y,x = a
    rev = t.profile([(16-who,s,days,y,x)],days[-1]+1)
    np.testing.assert_allclose(rev[-1][::-1],score,atol=1.e-14)
    y[:] = 1.
    raw,_,score = t.profile([a],days[-1]+1)
    assert not raw.any() and not score.any()
    y[-1] = 0.
    assert len(t.profile([a],days[-1]+1)[1])==n-1
    s[:] = days-1
    x[-1,0] = 0.
    params,rows = t.estimate([a],[],days[-1]+1)
    assert params['NR'][0]==(n>=22)
    assert rows[-1]['dates']==n
    assert rows[-1]['n']==17*n-1
    assert not params['NR'][1].any()


def test_no_self():
    a = sample(22)
    who,s,v,y,x = a
    y[:] = np.repeat(np.arange(1,23),17)
    y[who==0] = 1.
    raw,_,score = t.profile([a],v[-1]+1)
    assert raw[0,1]==0. and np.isclose(raw[1,1],1.)
    z = t.query(np.ones((1,17,23)),score,True)
    np.testing.assert_array_equal(z[0,16,7:],score[0])
    assert not t.query(np.ones((1,17,23)),score,False).any()


def test_stream():
    from hashlib import sha256
    one = np.ones((2,17),'<f8').tobytes()
    ledger = pd.DataFrame([dict(days=2,sha256=sha256(one).hexdigest())]*2)
    screen609.validate(one*2,ledger)
    for wrong in (one,one*2+b'x',b't'+one[1:]+one):
        with pytest.raises(ValueError):
            screen609.validate(wrong,ledger)
    with pytest.raises(ValueError):
        screen609.run(False,True)
