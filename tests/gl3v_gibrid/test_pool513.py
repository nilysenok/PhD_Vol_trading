import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug513_515 import design,labels,posterior,estimate,K


def panel():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=90)],names=['ticker','date']).to_frame(index=False)
    return x.assign(rv=1.+np.arange(len(x))%90)


def test_cut():
    a = panel()
    cut = pd.Timestamp('2014-07-26')
    q = design(a).query('date == @cut').assign(h=22)
    for k in K:
        def fit(b):
            x = design(b)
            return estimate(q,k,posterior(labels(x),k,cut))
        before = fit(a)
        pd.testing.assert_series_equal(before,fit(a[a.date<cut]))
        pd.testing.assert_series_equal(before,fit(a.assign(rv=a.rv.where(a.date<cut,0))))


def test_calendar():
    a = panel()
    a.loc[30,'rv'] = 0.
    x = design(a)
    assert x.B.iloc[31:53].isna().all() and x.B.iloc[53]>0
    z = labels(x)
    assert len(z[z.y.eq(0)])==2
    assert (z.tp-z.date).dt.days.eq(z.h).all()
    assert x.loc[30,63]==1 and x.loc[31,63]==1
    assert np.isnan(x.loc[121,63])


def test_exclusion():
    a = panel()
    a.loc[a.ticker.gt('I'),'rv']=1.
    x = design(a)
    assert x.loc[22,63]==0 and x.loc[22+90*10,63]==1
    y = labels(x)
    t = pd.Timestamp('2014-06-02')
    for k in K:
        s = estimate(y,k,posterior(y,k,t))
        np.testing.assert_array_equal(s[y[k].notna()],y.B[y[k].notna()])


def test_repeated_target():
    date = pd.Timestamp('2016-01-02')
    a = pd.DataFrame({'ticker':['A','B','B'],'h':[1,1,5],5:0,'r':[2.,6.,0.],
                      'tp':[date,date,date],'drop_train':False})
    post = posterior(a,5,date+pd.Timedelta(days=1))
    g = (22+8/3)/23
    assert post[0].loc[0]==g
    assert post[1].loc[0,1]==(22*g+4)/23
    assert posterior(a,5,date)[0].empty


def test_boundary():
    from models_v2.gl3v.gibrid.krug513_515 import boundary
    for branch,y in [('full',2017),('extended',2017),('T2019',2019)]:
        assert boundary(branch,pd.Period(f'{y}Q1'))==pd.Timestamp(y-1,1,1)
        assert boundary(branch,pd.Period(f'{y}Q2'))==pd.Timestamp(y,4,1)


def test_fallback():
    from models_v2.gl3v.gibrid.krug513_515 import forecast
    p = pd.DataFrame(dict(C=[1.],M=1.,w=.5,L=1.,f_harj=1.,D=0.,H152_P22=1.))
    out = forecast(p,pd.DataFrame({5:[2.],22:[1.],63:[np.nan]}),513)
    assert out['P63'].H513_P63.iloc[0]==1. and out['P63'].b3.iloc[0]==0.
    assert out['P5'].H513_P5.iloc[0]==1.25
