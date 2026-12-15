import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import band589 as m


def test_minimax():
    r = np.array([1.,.5,.9,2.,4.,.1,2.])
    a = np.array([2.,.4,.4,1.3,1.3,.4,.7])
    b = np.array([3.,.7,.7,1.8,1.8,1.1,1.1])
    out = m.limit(r,a,b)
    np.testing.assert_array_equal(out,[1.,.7,.9,1.3,1.3,1.,1.])
    def worst(x):
        return np.maximum(a*(1/x-1),b*(1/x-1))+np.log(x)
    for x in np.linspace(np.ones_like(r),r,300):
        assert (worst(out)<=worst(x)+1.e-14).all()
    assert (abs(np.log(out))<=abs(np.log(r))).all()
    assert m.side(np.array([1+1.e-14,1-1.e-14])).tolist()==[0,0]
    with pytest.raises(ValueError):
        m.limit(r,b,a)


def test_centers():
    g = pd.DataFrame(dict(ticker=['A','A','B'],tp=[1,2,2],lo=[1.,3.,5.],hi=[4.,5.,6.]))
    frame = pd.DataFrame(list(m.estimate(g,['A','B','C'])),columns=m.COLUMNS[3:4]+m.COLUMNS[5:])
    a,b,c = frame.itertuples(index=False)
    assert a.others==1 and a.other_dates==1 and b.other_dates==2
    assert a.aI==26/24 and a.bI==31/24 and b.aI==27/23
    assert a.aG==pytest.approx((22*b.aI+4)/24)
    assert c.aG==pytest.approx((a.aI+b.aI)/2)
    assert c.n==0 and c.others==2 and c.dates==2
    assert a.aD==b.aD==c.aD==(22+1+4)/24
    assert a.bD==(22+4+5.5)/24
    assert list(m.estimate(g.iloc[:0],['A']))[0][-6:]==(1.,)*6


def test_delay():
    g = pd.DataFrame(dict(ticker='A',h=1,date=pd.date_range('2015-01-17',periods=9),
                          tp=pd.date_range('2015-01-18',periods=9),B=1.,y=0.,early5=1.,early22=2.,
                          drop_train=[False,False,True]+[False]*6))
    def lookup(b):
        f = g[m.KEY+['h']].copy()
        for k in m.K:
            f[k] = .9
        return f
    cut = pd.Timestamp('2015-01-22')
    names = list('ABCDEFGHIJKLMNOPQ')
    base = m.build(g,cut,lookup,names)
    assert base.loc[1,5,'A',-1].n==3
    assert base.loc[1,5,'A',-1].aI==22/25
    assert base.loc[1,5,'A',-1].aG==22/25
    for other in (g[g.tp.lt(cut)],g.assign(y=g.y.where(g.tp.lt(cut),999.))):
        pd.testing.assert_frame_equal(m.build(other,cut,lookup,names),base,check_exact=True)
    shifted = g.copy()
    shifted.loc[0,'tp'] = pd.Timestamp('2015-01-28')
    assert m.build(shifted,cut,lookup,names).loc[1,5,'A',-1].n==2
    cold = m.build(g,pd.Timestamp('2015-01-01'),lookup,names)
    assert cold.n.eq(0).all() and cold.aD.eq(1.).all()


def test_zero_donor():
    raw = pd.DataFrame(dict(date=pd.date_range('2015-04-01',periods=22),rv=.01,jump=0.,ticker='A'))
    bars = pd.DataFrame(dict(timestamp=pd.date_range('2015-03-31',periods=23),close=10.))
    assert m.signal.completed(raw,bars).total_up.notna().sum()==1
    raw.loc[1,'rv'] = 0.
    assert m.signal.completed(raw,bars).total_up.isna().all()
