import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, depth604 as f, option597 as o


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


def test_integrals():
    n,u,t,r = f.mark(10.,np.ones(16))
    assert n==120 and u==0 and t==10.
    np.testing.assert_array_equal(r,[1.,0.,9.,10.,0.,0.,1.,0.,9.])
    y = np.arange(16,dtype=float)
    y[-1] = np.nan
    n,u,t,r = f.mark(5.,y)
    assert n==105 and t+u==5.
    sums = np.zeros(3)
    for h in range(5):
        count = (y>h).sum()
        rest = 15-count
        sums += [count*(count-1),2*count*rest,rest*(rest-1)]
    np.testing.assert_allclose(sums/240.,r[:3])
    np.testing.assert_array_equal(r,f.mark(5.,y[::-1])[-1])
    np.testing.assert_allclose(r.reshape((3,3)).sum(axis=1),t)


def test_targets():
    names = np.arange(17)
    v = np.ones(17,int).astype('datetime64[D]')
    y = np.ones(17)*5
    y[0] = 4.
    v[1] += 1
    a = f.layers((names,v,y,names))
    assert a[-1][0,1:].sum()==0.
    assert a[-1][1,1]==1.
    assert (a[-1][2:,0]==105).all()
    with pytest.raises(ValueError):
        f.estimate([a],names,v[1])
    frame,syms,d = fixture()
    _,tp = p.labels(frame,d,syms,5)
    assert tp[40,2]==tp[41,3]==d[46]


@pytest.mark.parametrize('n',[21,22])
def test_fit(n):
    z = np.arange(n)*.5
    tail = np.maximum(0.,z-4.)
    x = np.arange(n)%2
    for ch in f.CHANNELS:
        status,levels,r = f.learn(z,tail,x,ch)
        assert status==('short' if n<22 else 'ok')
        for q in levels:
            assert (q>0.).all()
        if n==21:
            continue
        p0 = r['k']/r['n']
        m = r['total']/r['k']
        prior = np.sqrt(n)*p0
        for j in ('0','1'):
            mx = (r['r'+j]+prior*m)/(r['k'+j]+prior)
            direct = (r['r'+j]+prior*m)/(r['n'+j]+np.sqrt(n))
            assert np.isclose(r['p'+j]*mx,direct)
        assert f.learn(z,tail*0,x,ch)[0]=='empty'
        assert f.learn(z,tail,x*0,ch)[0]=='constant'
