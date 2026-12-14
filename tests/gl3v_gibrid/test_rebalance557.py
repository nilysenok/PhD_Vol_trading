import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import rebalance557 as r, month557 as m
from test_arrival549 import data, build


@pytest.mark.parametrize('h',[1,5,22])
def test_calendar_reference(h):
    axis = pd.date_range('2015-12-01','2016-03-31')
    dates = axis[(axis.dayofweek<5)|(axis.day%4==0)]
    dates = dates.delete([3,5,8,9,21])
    values = m.calendar_features(tuple(dates),h)
    assert values.p.iloc[:h+1].isna().all()
    for j in range(h+1,len(dates)):
        t = dates[j]
        b = t + pd.offsets.BDay(h)
        row = values.iloc[j]
        def close(d):
            return d == d+pd.offsets.BMonthEnd(0)
        assert row.q==int(close(b)) and row.z==int(close(b+pd.Timedelta(days=7)) and
                                                     (b+pd.Timedelta(days=7)).month==b.month)
        ref = []
        for i in range(j-h):
            v = t+(dates[i+h]-dates[i])
            ref.append([dates[i].weekday()==t.weekday(),close(v),
                        close(v) and t.month==v.month and t.year==v.year,
                        (dates[i+h]-dates[i+h-1]).days,close(dates[i+h])])
        allrows = np.array(ref,dtype=float)
        match = allrows[allrows[:,0]==1]
        est = (match.sum(0)+allrows.mean(0))/(1+len(match))
        np.testing.assert_allclose(row[['p','p0','expected_gap']],est[1:4],atol=1.e-15)
        assert row.f0==pytest.approx(allrows[:,4].mean())
    pd.testing.assert_frame_equal(values.iloc[:-13],m.calendar_features(tuple(dates[:-13]),h),check_exact=True)
    assert m.boundary(2016,2)==pd.Timestamp('2016-02-29')
    with pytest.raises(ValueError):
        m.calendar_features(tuple(dates[::-1]),h)


def test_drift():
    d = pd.to_datetime(['2014-12-31','2015-01-03','2015-01-06','2015-01-20','2015-01-21','2015-02-02'])
    p = pd.DataFrame(1.,index=d,columns=list('ABCDEFGHIJKLMNOPQ'))
    p.iloc[1,0] = 2.
    p.iloc[2,1] = np.nan
    got = m.displacement(d,p)
    assert got.has_drift.tolist()==[0,0,1,1,0,0]
    assert got.A.iloc[3]==pytest.approx(np.log(2.))
    assert got.B.iloc[2]==pytest.approx(-np.log(2.)/16)
    assert got.duration.iloc[3]==3
    assert (m.displacement(d,p.iloc[:0])==0.).all(axis=None)


def test_window():
    ts = pd.to_datetime(['2015-01-02 10:00','2015-01-02 18:20','2015-01-02 18:30','2015-01-03 17:50'])
    q = pd.DataFrame(dict(timestamp=ts,open=1.,close=[1.,2.,3.,1.],volume=[2.,1.,1.,1.]))
    got = m.daily(q)
    np.testing.assert_allclose(got.iloc[0],[2.,4.,.5,1.,np.log(2.)])
    assert got.iloc[1][['uc','ec','rc']].isna().all()
    with pytest.raises(ValueError):
        m.daily(q.iloc[[0,0]])


def test_empty_and_duplicate_layout():
    w = np.arange(24.).reshape(8,3)
    w[:,2],w[:,1] = w[:,0],1.
    x,fit = r.layout(w)
    assert fit[0]==[0]
    w[:,2],w[:,1] = 11.,np.arange(8.)
    np.testing.assert_array_equal(x,r.layout(w,fit))


def test_fit_without_future():
    x = data(186)
    cut = x.date[149]
    rng = np.random.default_rng(551)
    days = {t:pd.DataFrame(rng.uniform(.2,1.,(len(g),5)),columns=['price','T','uc','ec','rc'],
                           index=g.date) for t,g in x.groupby('ticker')}
    def run(x,days):
        a,b,_ = build(x)
        panel = m.attach(a,b,days)
        model = r.fit(panel,cut)
        request = panel[0].loc[a.date.eq(cut),m.KEY+m.FEATURES].copy()
        request.loc[request.ticker.eq('B'),'log_T'] = np.nan
        out = []
        for h in m.HS:
            frame, diag = r.adjust(request,h,model)
            assert frame.iloc[1].nunique()==1
            assert np.isfinite(frame).all(axis=None) and frame.gt(0.).all(axis=None)
            assert max(d['pg'] for d in diag)<=1.e-9 and sum(d['available'] for d in diag)==48
            train = r.mem.mature(panel,cut).query("ticker=='A'")
            g = train[train.h.eq(h)]
            g = g.loc[r.support(g,h)]
            assert r.estimate(g.iloc[:21],h)[1] is None
            assert len(r.estimate(g.iloc[:22],h)[1])==8
            xs = r.inputs(g,h)
            assert [v.shape[1] for v in xs]==[26,28,27,27,29,29,32,31]
            for w,(fit,b,pg,padded) in zip(xs,model[1][h,'A'][2][1]):
                X = r.layout(w,fit)
                ratio = g.y.to_numpy()/g.B.to_numpy()
                grad = np.sum(X*(1-ratio*np.exp(np.sum(-X*b,axis=1)))[:,None],axis=0)+22*b
                assert r.order.residual(b,grad)<1.e-9
                np.testing.assert_array_equal(b,padded[[0,*[1+k for k in fit[0]]]])
            out.append(frame.reset_index(drop=True))
        return out
    old = run(x,days)
    x.loc[x.date.ge(cut),'rv'] = 0.
    for q in days.values():
        q.loc[cut:,:] = np.nan
    for new in (run(x[x.date<=cut],{k:v.loc[:cut] for k,v in days.items()}),
                run(x[~((x.date>cut)&(x.date.dt.day%3==0))],days)):
        for f,g in zip(old,new):
            pd.testing.assert_frame_equal(f,g,check_exact=True)
