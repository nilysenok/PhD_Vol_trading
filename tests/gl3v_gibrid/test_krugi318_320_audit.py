from pathlib import Path
from fractions import Fraction
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit318',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi318_320.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_fresh_day_excluded_self_excluded_and_exact_half():
    j=np.array([[0,0,0],[0,1,0]])
    E,A,stats=a.exposure(j,318)
    np.testing.assert_array_equal(E[0],0.)
    assert E[1,0]==.5 and A[1,0]==2 and E[1,1]==0
    assert stats['equal']>=1
    num,den=a.window(j,1,0);np.testing.assert_array_equal(np.diag(num),0)


def test_directed_relation_uses_previous_complete_session_and_empty_old_window():
    j=np.array([[0,1],[1,0],[0,1],[1,0],[0,1],[1,0],[0,1]])
    simultaneous,_,_=a.exposure(j,318);directed,_,_=a.exposure(j,319);stable,_,_=a.exposure(j,320)
    assert simultaneous[-1,0]==0 and directed[-1,0]==1 and stable[-1,0]==0


def test_persistent_link_requires_both_recent_and_previous_252_windows():
    j=np.zeros((506,2),dtype=np.int64);j[:,1]=np.arange(506)%2
    j[:253,0]=j[:253,1];j[253:,0]=1-j[253:,1]
    recent,_,_=a.exposure(j,319);both,_,_=a.exposure(j,320)
    assert recent[-1,0]==1 and both[-1,0]==0


def test_directed_count_excludes_first_without_predecessor_and_keeps_window_position():
    j=np.zeros((255,2),dtype=np.int64);j[0,1]=1;j[1,0]=1
    n,d=a.window(j,252,1);assert Fraction(int(n[0,1]),int(d[0,1]))==Fraction(501,756)
    n,d=a.window(j,253,1);assert Fraction(int(n[0,1]),int(d[0,1]))==Fraction(503,759)
    n,d=a.window(j,254,1);assert Fraction(int(n[0,1]),int(d[0,1]))==Fraction(252,508)


def test_exact_rational_half_and_rounded_below_half_do_not_change_group():
    value,state,relation=a.exact_ratio([0,1,1],[1,3,3],[0,1,0])
    assert value==.5 and state==2 and relation=='equal'
    scale=10**18
    value,state,relation=a.exact_ratio([0,scale,scale+1],[1,scale,scale],[0,1,0])
    assert value<.5 and state==1 and relation=='below'
    value,state,relation=a.exact_ratio([0,scale,scale+1],[1,scale,scale],[0,0,1])
    assert value>=.5 and state==2 and relation=='above'


def test_complete_fixed_universe_strict_before_query_and_future_mutation():
    universe=('A','B','C');rows=[]
    for day in pd.date_range('2020-01-01',periods=4):
        for ticker in universe:
            if day==pd.Timestamp('2020-01-02') and ticker=='C':continue
            rows.append(dict(ticker=ticker,date=day,rv=2.,jump=1. if ticker=='B' and day>=pd.Timestamp('2020-01-02') else 0.))
    raw=pd.DataFrame(rows);q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-03','2020-01-04'])})
    assert a.complete(raw,universe).index.tolist()==list(pd.to_datetime(['2020-01-01','2020-01-03','2020-01-04']))
    E,A=a.features(raw,q,318,universe);np.testing.assert_allclose(E,[0.,.5]);assert A.tolist()==[0,2]
    changed=raw.copy();changed.loc[changed.date.ge('2020-01-04'),['rv','jump']]=np.nan
    e,b=a.features(changed,q,318,universe);np.testing.assert_array_equal(E,e);np.testing.assert_array_equal(A,b)


def test_channel_forecast_keeps_C0_and_positive_jump_target_distinct_from_network_flag(monkeypatch):
    p=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-04']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-06']),'rv':[3.,4.,5.],a.BASE:[1.]*3,
       'state':[0,0,2],'C':[1.]*3,'M':[1.]*3,'w':[.25]*3,'L':[1.]*3,'D':[0.]*3,'f_harj':[1.]*3})
    monkeypatch.setattr(a,'frozen',lambda period,h:p)
    monkeypatch.setattr(a,'jump_labels',lambda period,h:np.array([.1,0.,.5]))
    monkeypatch.setattr(a,'network',lambda period,n:(None,None,None))
    monkeypatch.setattr(a,'align',lambda *args:(np.zeros(3),np.zeros(3,dtype=int)))
    result=a.forecasts('T2019',22,318)['P22']
    np.testing.assert_array_equal(result.normal,result.normal0)
    assert result.prob.iloc[1]>0 and .1<3/2
    np.testing.assert_array_equal(result.gC,0);assert result.gP.tolist()==[0,0,0] and result.gS.tolist()==[0,0,2]
    expected=result.C*(result.M*(result.w*result.f_harj+(1-result.w)*result.L)*np.exp(result.B)+result.D)
    np.testing.assert_array_equal(result.H318_P22,expected)
