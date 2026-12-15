import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, cross607 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_history():
    panel,names,d = fixture()
    result = f.inputs(panel,names,d[70:80])
    changed = panel.copy()
    changed.loc[changed.date>=pd.Timestamp(d[79]),['rv','jump']] = 1.e-20
    for q in (changed,panel[panel.date<pd.Timestamp(d[79])]):
        for a,b in zip(result,f.inputs(q,names,d[70:80])):
            np.testing.assert_array_equal(a,b)
    x,m = f.inputs(panel,names,d[40:90])
    assert not (m[:,3]&(1<<3)).any()
    assert not (m[6:8,3]&(1<<2)).any()
    assert m[40,0] and not m[41,0]
    b = np.ones(x.shape[:2])
    i,tp,z,k = f.past(panel,names,d[40:90],5,b,b,x)
    assert not ((i==0)&(tp==d[80])).any()
    assert not ((i==2)&(tp==d[45])).any()
    assert ((k>=0)&(k<=7)).all()


@pytest.mark.parametrize("h,j",[(1,1),(5,3),(22,11)])
def test_midpoint(h,j):
    frame,syms,d = fixture()
    frame.loc[(frame.ticker=='T04')&frame.date.eq(d[80]),'rv'] = 0.
    hist = o.trajectory(frame,syms,d[38])
    start = d[38:90]
    x,_ = f.inputs(frame,syms,start)
    _,bases = f.ref.features(hist,start)
    xp = bases[:,:,[1,5,22].index(h)]
    a = f.past(frame,syms,start,h,xp,xp,x)
    result = f.midpoint(a,hist,frame,syms,h)
    who,v,z,k,s,w,y,b,hit = result
    for i,name in enumerate(syms):
        ids = who==i
        days = frame.loc[frame.ticker.eq(name),'date'].to_numpy('datetime64[D]')
        pos = days.searchsorted(s[ids])
        np.testing.assert_array_equal(days[pos+h],v[ids])
        np.testing.assert_array_equal(days[pos+j-1],w[ids])
    if h==1:
        assert (hit[(who==0)&(w==d[80])]==-1).any()
        assert (hit[(who==5)&(w==d[80])]==0).any()
    with pytest.raises(ValueError):
        f.estimate([(*result,f.peers(result))],syms,v.max())



@pytest.mark.parametrize('n',[12,13,17])
def test_aligned(n):
    who = np.arange(17)
    hit = who%2
    end = who%3==0
    d = np.zeros(17,int).astype('datetime64[D]')
    w = d.copy()
    w[n:] += 1
    sample = (who,d+2,2.*end,who,d,w,who,who,hit)
    c = f.peers(sample)
    assert c[0,1]==n-1
    assert c[0,0]==2**n-2
    np.testing.assert_array_equal(f.peers([a[::-1] for a in sample])[::-1],c)
    if n==12:
        with pytest.raises(ValueError):
            f.joint(hit,end.astype(int),c)
        return
    tables = f.joint(hit[:1],end[:1].astype(int),c[:1])
    truth = np.mean([hit[i]*end[j] for i in range(1,n) for j in range(1,n) if i!=j])
    assert np.isclose(tables[4,0,1,1],truth)
    hit[1] = -1
    assert f.peers(sample)[0,1]==n-2


@pytest.mark.parametrize('n',[21,22])
def test_identity(n):
    v = np.arange(n)
    x = v%2
    h = v%3==0
    d = v%5==1
    c = np.stack((v,v*0+12,h*12,d*12,(h&d)*12),axis=1)
    for ch in f.CHANNELS:
        status,levels,rows = f.learn(d*2.,h.astype(int),x,c,ch)
        assert (status=='ok')==(n>=22)
        np.testing.assert_allclose(levels[:,0],1.)
    z = np.ones((3,1))
    params = {(0,r):('ok',np.stack([np.full(7,.75),np.full(7,1.25)])) for r in 'IMB'}
    out,_ = f.issue(np.ones((3,1,2,3),int),z,z,params,['a'])
    assert tuple(out)==f.RULES


def test_full_branch_synthetic(monkeypatch):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen607
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen607,'source',lambda end:panel)
    out = defaultdict(list)
    screen607.branch('fake',2015,BytesIO(),out)
    assert len(out['ledger'])==26*3
    assert len(out['peers'])==len(out['past'])>0
