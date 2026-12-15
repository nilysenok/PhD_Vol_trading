"""Synthetic K576 mechanisms and causality; no real source reads."""
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
import krug573 as m


def test_fortnight_strict_votes():
    y=np.ones((3,22));y[0,11:17]=2;y[1,11:16]=2;y[2,:11]=2
    x=m.signals(y,np.zeros_like(y))
    np.testing.assert_array_equal(x[:,0],[1,0,0])


def test_adjacent_extremes_earlier_ties():
    y=np.ones((3,22));y[0,5:7]=9;y[1,[5,7]]=9
    # With all ties the first and second positions are selected.
    np.testing.assert_array_equal(m.signals(y,np.zeros_like(y))[:,1],[1,0,1])
    n=0
    for a,b in combinations(range(22),2):
        y=np.ones((1,22));y[0,a]=3;y[0,b]=2
        n+=int(m.signals(y,np.zeros_like(y))[0,1])
    assert n==21 and n/231==2/22


def test_centroids_zero_mass_direction_and_threshold():
    y=np.ones((4,22));j=np.zeros_like(y);j[0,-1]=.9;j[1,0]=.9;j[2]=y[2]
    np.testing.assert_array_equal(m.signals(y,j)[:,2],[1,0,0,0])
    assert m.signals(y[:1],np.ones((1,22))*.5)[0,2]==0
    # An almost coincident centroid remains below the prescribed threshold.
    j=np.ones((1,22))*.5;j[0,-1]+=1e-14
    assert m.signals(y[:1],j)[0,2]==0


def test_units_and_time_reversal():
    y=np.arange(1,23,dtype=float)[None,:];j=y*np.linspace(.05,.95,22)
    a=m.signals(y,j)
    np.testing.assert_array_equal(a,m.signals(y*10000,j*10000))
    assert a[0,0]==1 and m.signals(y[:,::-1],j[:,::-1])[0,0]==0
    assert a[0,2]==1 and m.signals(y[:,::-1],j[:,::-1])[0,2]==0


def example():
    return pd.DataFrame(dict(date=pd.date_range('2015-03-01',periods=35),rv=np.arange(1,36,dtype=float),jump=np.arange(1,36,dtype=float)*.4))


def test_window_past_only_and_crop():
    s=example();cut=s.date.iloc[28]
    a=m.profile(s,'a');b=m.profile(s[s.date<cut],'a')
    pd.testing.assert_frame_equal(a.loc[a.index<cut],b)
    changed=s.copy();changed.loc[changed.date>=cut,['rv','jump']]=[1e9,0]
    pd.testing.assert_frame_equal(a.loc[a.index<cut],m.profile(changed,'a').loc[lambda t:t.index<cut])
    q=pd.DataFrame({'ticker':['a'],'date':[cut],'B':[s.rv.iloc[6:28].mean()]})
    aa=m.append({'a':a},q);bb=m.append({'a':b},q)
    pd.testing.assert_frame_equal(aa,bb)
    assert aa.feature_source.item()<cut
    assert a.iloc[:21].isna().all().all()


def test_missing_or_zero_window_and_break():
    s=example();s.loc[20,'rv']=0;s.loc[20,'jump']=0
    assert m.profile(s,'a').iloc[21:].isna().all().all()
    s=example();s.loc[20,'jump']=np.nan
    with pytest.raises(AssertionError):m.profile(s,'a')
    s=example();s.date+=m.BAD-s.date.iloc[20]
    assert m.profile(s,'IRAO').iloc[21:].isna().all().all()
    assert m.profile(s,'a').iloc[21:].notna().all().all()


def test_nested_empty_cells_ties_and_reused_observations():
    y=np.full(22,4.);f=np.full(22,2.);B=np.ones(22);x=np.zeros(22,int)
    a=m.nested(y,f,B,x)
    assert a['P']['M']==1 and list(a['P']['counts'])==[22,0,0,0]
    assert a['P']['values'][0]==3.75 and a['V']['values'][0]==3.5
    assert a['P']['values'][1]==a['V']['values'][1]==3.5
    assert a['P']['values'][2]==a['P']['values'][3]
    # Constant x does not identify an incremental effect; the repeated smoothing differs.
    assert a['P']['contrast']==-.125
    np.testing.assert_array_equal(a['P']['values'],2*a['T']['values'])


def test_zero_targets_and_absolute_vs_relative():
    B=np.linspace(1,3,44);f=B*2;x=np.arange(44)%2;y=np.resize([0.,2.,4.],44)
    a=m.nested(y,f,B,x);b=m.nested(y*5,f*5,B*5,x)
    for name in ('P','V'):
        np.testing.assert_allclose(b[name]['values'],a[name]['values']*5,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(b['T']['values'],a['T']['values'],rtol=1e-14,atol=1e-14)
    assert not np.allclose(a['P']['values'],a['T']['values']*f.mean())
    assert all((v['values']>0).all() for v in m.nested(np.zeros(44),f,B,x).values())


def test_frozen_median_and_sign_contrast():
    y=np.linspace(.1,10,44);B=np.repeat([1.,2.],22);f=B;x=np.tile([0,1],22)
    a=m.nested(y,f,B,x);assert a['P']['M']==1.5
    v=a['P']['values'];assert a['P']['contrast']==.5*((v[1]-v[0])+(v[3]-v[2]))
    for name in ('P','V','T'):assert len(a[name]['beta'])==10


def test_future_history_removed_queries_fixed(monkeypatch):
    monkeypatch.setattr(m,'H',(1,));monkeypatch.setattr(m,'TICKERS',('a',))
    monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
    monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    dates=pd.date_range('2015-02-01',periods=60);y=np.resize([.5,2.,4.],60)
    p=pd.DataFrame(dict(ticker='a',date=dates,tp=dates+pd.Timedelta(days=1),h=1,B=1.,rv=y,target_jump=np.minimum(.3,y),x5=np.arange(60)%2,x22=np.arange(60)%2,x63=np.arange(60)%2,window_B=1.))
    cut=dates[35];query=p[p.date.ge(cut)].copy().reset_index(drop=True)
    expected=m.predict(query,m.fit(p,cut),True)
    history=p.copy();history.loc[history.tp.ge(cut),['B','rv','target_jump','x5','x22','x63','window_B']]=[100.,1e8,1e8,1,1,1,100.]
    for data in [history,p[p.tp.lt(cut)]]:
        actual=m.predict(query,m.fit(data,cut),True)
        for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)


def test_no_permission_no_io():
    for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
        with pytest.raises(AssertionError):m.read_raw(end)
