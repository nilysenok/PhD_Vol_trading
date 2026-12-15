import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug588_590 as m
from models_v2.gl3v.gibrid import signal588 as s


def test_shape_and_composition():
    r = [10]*17+[10,10,12,11,7]
    q = [0]*17+[2]*5
    assert s.signs(r,q)==(False,False,True)
    y = [10]*17+[7,11,12,10,10]
    assert s.signs(y,q)==(False,True,True)
    assert s.signs(y,q[::-1])==(False,True,False)
    assert np.isnan(s.signs([1]*17+[0]*5,q)).all()
    assert s.signs([x*2**50 for x in y],q)==(False,True,True)
    with pytest.raises(ValueError):
        s.signs([],[])


def test_donors_and_cutoff():
    rows = []
    names = [f'X{i}' for i in range(17)]
    for i,t in enumerate(names):
        rows.append((t,pd.Timestamp('2016-01-01')+pd.Timedelta(days=i%2),1.,float(i<9),0.,1.,1.))
    h = pd.DataFrame(rows,columns=['ticker','date',*s.BITS[:3],'early5','early22'])
    when = [pd.Timestamp('2016-01-03')]
    a = s.requests(h,when,names)
    assert a.set_index('ticker').donors.to_dict()=={name:int(i>=9) for i,name in enumerate(names)}
    future = h.assign(date=when[0],total_up=0.,rise_skew=0.,early5=3000.)
    pd.testing.assert_frame_equal(a,s.requests(pd.concat([h,future]),when,names),check_exact=True)
    b = s.requests(h.iloc[1:],when,names)
    assert b.donors.isna().all() and b.ready5.sum()==16
    assert s.requests(h,[pd.Timestamp('2016-01-02')],names).donors.isna().all()


def test_neutrality():
    f = pd.DataFrame(dict(C=[1.,2.,3.],M=3.,D=[0.,1.,4.],w=.25,L=4.,f_harj=8.))
    f['H152_P22'] = f.C*(f.M*5.+f.D)
    f.loc[0,'H152_P22'] = np.nextafter(15.,16.)
    p,t = pd.Series([5.,1.,np.nan]),pd.Series([5.,2.,1.])
    r = m.relative(p,t)
    pd.testing.assert_series_equal(r,m.relative(p*3,t*3))
    out = m.apply_ratio(f,pd.DataFrame({k:r for k in m.K}),588)
    for k in m.K:
        np.testing.assert_array_equal(out[f'P{k}'][f'H588_P{k}'],[f.H152_P22[0],17.,57.])
    with pytest.raises(ValueError):
        m.relative(-p,t)


def test_envelope():
    rng = np.random.default_rng(591)
    group = pd.Series(np.arange(340)%17)
    y,a,b,p,t = [pd.Series(x) for x in np.exp(rng.normal(size=(5,340)))]
    r = p/t
    z = m.transfer(y,r,a,b,p,t,group,y.isna())
    log = np.log(r)
    def delta(anchor,step):
        return y/anchor*np.expm1(-step*log)+step*log
    def mean(value):
        return value.groupby(group).mean().mean()
    top = np.where(r>1,np.maximum(a,b),np.minimum(a,b))
    assert mean(delta(top,1.))==pytest.approx(z['worst'])
    for _ in range(10):
        assert mean(delta(a+(b-a)*rng.random(len(a)),1.))<=z['worst']
    d = 1.e-5
    assert mean((delta(a,d)-delta(a,-d))/(2*d))==pytest.approx(-z['moment5'],abs=1.e-8)
    np.testing.assert_allclose((delta(a,d)+delta(a,-d))/d**2,y/a*log**2,atol=1.e-8,rtol=1.e-8)
    assert mean(delta(a*4.,1.))==pytest.approx(z['K5']/4+z['H'])
