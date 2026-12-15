import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, bridge605 as f, option597 as o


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
        f.estimate([result],syms,v.max())


@pytest.mark.parametrize('n',[21,22,32])
def test_transition(n):
    z = np.arange(n)%2*2.
    hit = (np.arange(n)//2)%2
    x = (np.arange(n)//4)%2
    for c in f.CHANNELS:
        status,out,rows = f.learn(z,hit,x,c)
        assert (status=='ok')==(n>=22)
        if n==32:
            np.testing.assert_allclose(out,1.)
            status,out,rows = f.learn(z,hit,hit,'F')
            assert rows[0]['qx']!=rows[1]['qx']
            np.testing.assert_allclose(out[:,0],1.)
            assert f.learn(z,hit*0,x,c)[0]=='mid'
            assert f.learn(z*0,hit,x,c)[0]=='end'
            assert f.learn(z,hit,x*0,c)[0]=='x'
