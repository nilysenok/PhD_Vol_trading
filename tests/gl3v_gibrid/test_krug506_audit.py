from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked506',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krug506.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def sample(days=3,n=24):
 return pd.DataFrame([dict(ticker='A',timestamp=pd.Timestamp('2000-01-01')+pd.Timedelta(days=d,minutes=600+10*i),open=100.,close=100.) for d in range(days) for i in range(n)])

def test_balance_zero_equal_unequal_and_symmetry():
 np.testing.assert_array_equal(a.balanced([0,2,-2],[0,2,2]),[0.,1.,1.]);assert a.balanced(1,3)==.5;np.testing.assert_array_equal(a.balanced([-1,-3],[3,1]),[.5,.5])


def test_exact_last_six_first_six_price_endpoints_and_p5_reversal():
 p=sample(2);old=p.timestamp.dt.day.eq(1);new=~old;ix=p.index[new];p.loc[ix,'open']=120.;p.loc[ix,'close']=120.;p.loc[ix[5],'close']=100.;out=a.daily(p)
 assert out.iloc[1].x1==1 and out.iloc[1].x2==0 and out.iloc[1].x3==0
 # Bar6 (index6) must not replace the sixth bar index5.
 p.loc[ix[6],'close']=200.;assert a.daily(p).iloc[1].x1==1
 p.loc[p.index[old][-6],'open']=100/1.1;out=a.daily(p);assert out.iloc[1].x2==a.balanced(np.log(1.1),np.log(1.2))


def test_p63_weak_first_hour_strict_inequality_and_gap_guard():
 p=sample(2);ix=p.index[p.timestamp.dt.day.eq(2)];p.loc[ix,'open']=120.;p.loc[ix,'close']=120.;p.loc[ix[-1],'close']=144.;out=a.daily(p);assert out.iloc[1].x3==1
 p.loc[ix[5],'close']=144.;assert a.daily(p).iloc[1].x3==0
 for gap in [2.,.5,3.]:
  q=sample(2);ix=q.index[q.timestamp.dt.day.eq(2)];q.loc[ix,'open']=100*gap;q.loc[ix,'close']=100*gap;q.loc[ix[5],'close']=100.;assert not a.daily(q)[['x1','x2','x3']].to_numpy().any()


def test_individual_24_bars_boundaries_and_last_two_eligible_dates():
 p=sample(3);middle=p.timestamp.dt.day.eq(2);p=p.drop(p.index[middle][-1]);p.loc[p.timestamp.dt.day.eq(3),'open']=120.;p.loc[p.timestamp.dt.day.eq(3),'close']=120.;ix=p.index[p.timestamp.dt.day.eq(3)];p.loc[ix[5],'close']=100.;out=a.daily(p);assert list(out.date.dt.day)==[1,3] and out.iloc[-1].x1==1
 # Individual windows work without16other papers, and off-window bars do not create24.
 q=sample(1,n=23);extra=q.iloc[:1].copy();extra.timestamp=pd.Timestamp('2000-01-01 18:20:30');assert a.daily(pd.concat([q,extra],ignore_index=True)).empty


def test_future_change_and_removal_do_not_affect_active_past():
 p=sample(4);ix=p.index[p.timestamp.dt.day.eq(2)];p.loc[ix,'open']=120.;p.loc[ix,'close']=120.;p.loc[ix[5],'close']=100.;query=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2000-01-03','2000-05-01'])));cut=pd.Timestamp('2000-01-03');want=a.activity(query.iloc[:1],a.daily(p));assert want[0][0,0]==1
 changed=p.copy();changed.loc[changed.timestamp>=cut,['open','close']]*=20
 for q in [changed,p.loc[p.timestamp<cut]]:
  got=a.activity(query.iloc[:1],a.daily(q));np.testing.assert_array_equal(got[0],want[0]);np.testing.assert_array_equal(got[1],want[1])
 # No invented staleness filter: the last eligible date remains the query source.
 _,date=a.activity(query,a.daily(p));assert date[1]==np.datetime64('2000-01-04')


def test_projection_shrinkage_signs_no_r_clipping_and_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A','B','A','A'],date=pd.to_datetime(['2000-01-01','2000-01-01','2000-01-03','2000-01-04']),tp=pd.to_datetime(['2000-01-02','2000-01-02','2000-01-04','2000-01-05']),rv=[21.,.1,.1,.1],H152_P22=[1.]*4));x=np.zeros((4,3));x[0,1]=.5;want=(10+17*(10/17.25))/17.25
 b=a.coefficients(p,x,1);assert b[0]==0 and b[2]==want
 changed=p.copy();changed.loc[changed.tp>=pd.Timestamp('2000-01-03'),'rv']=1e10;np.testing.assert_array_equal(a.coefficients(changed,x,1)[:3],b[:3])
 x[:,0]=1;assert (a.coefficients(p,x,0)<=0).all() and (a.coefficients(p,x,0)>=-.5).all();p.rv=.001;assert (a.coefficients(p,x,1)>=0).all()


def test_p5_positive_forecast_and_signal_scale_invariance():
 p=sample(2);ix=p.index[p.timestamp.dt.day.eq(2)];p.loc[ix,'open']=120.;p.loc[ix,'close']=120.;p.loc[ix[5],'close']=100.;want=a.daily(p);q=p.copy();q[['open','close']]*=11.;np.testing.assert_allclose(a.daily(q)[['x1','x2','x3']],want[['x1','x2','x3']],rtol=1e-12,atol=1e-14);assert (1-.5*want.x1).ge(.5).all()
