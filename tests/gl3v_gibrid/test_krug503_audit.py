from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked503',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krug503.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def sample(days=3):
 return pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2000-01-01')+pd.Timedelta(days=d),rv=2.,jump=0.,rsv_neg=0.,rv_evening=0.) for d in range(days) for t in a.TICKERS])

def test_transfer_excludes_own_and_uses_new_carriers_only():
 p=sample();p.loc[p.ticker.eq('ALRS')&p.date.eq('2000-01-02'),'jump']=1.;q=pd.DataFrame(dict(ticker=['AFLT','ALRS','AFLT'],date=pd.to_datetime(['2000-01-03','2000-01-03','2000-01-04'])));x,d=a.activity(q,p)
 np.testing.assert_array_equal(x[:,0],[1,0,0]);assert d[0]==np.datetime64('2000-01-02')
 p.loc[p.ticker.eq('ALRS')&p.date.eq('2000-01-01'),'jump']=1.;np.testing.assert_array_equal(a.activity(q,p)[0][:,0],0.)


def test_evening_and_persistent_down_strict_majority_and_inclusive_half():
 p=sample(2);peers=a.TICKERS[1:9];p.loc[p.ticker.isin(peers),'rsv_neg']=1.;p.loc[p.ticker.isin(peers)&p.date.eq('2000-01-02'),'rv_evening']=1.;q=pd.DataFrame(dict(ticker=['AFLT'],date=pd.to_datetime(['2000-01-03'])));np.testing.assert_array_equal(a.activity(q,p)[0],[[0,0,0]])
 p.loc[p.ticker.eq(a.TICKERS[9]),'rsv_neg']=1.;p.loc[p.ticker.eq(a.TICKERS[9])&p.date.eq('2000-01-02'),'rv_evening']=1.;np.testing.assert_array_equal(a.activity(q,p)[0],[[0,1,1]])
 p.loc[p.ticker.eq('AFLT')&p.date.eq('2000-01-02'),['rsv_neg','rv_evening']]=1.;np.testing.assert_array_equal(a.activity(q,p)[0],[[0,0,0]])


def test_common_two_dates_full17_finite_RV_and_no_invented_expiry():
 p=sample(3);p.loc[p.ticker.eq('ALRS')&p.date.eq('2000-01-02'),'jump']=1.;p.loc[p.ticker.eq('ALRS')&p.date.eq('2000-01-03'),'rv_evening']=np.nan;q=pd.DataFrame(dict(ticker=['AFLT']*3,date=pd.to_datetime(['2000-01-02','2000-01-03','2000-03-01'])));x,d=a.activity(q,p)
 np.testing.assert_array_equal(x[:,0],[0,1,1]);assert pd.isna(d[0]) and d[2]==np.datetime64('2000-01-02')
 assert len(a.common_states(p)[0])==2
 p.loc[p.date.eq('2000-01-01')&p.ticker.eq('VTBR'),'rv']=0.;assert not a.activity(q,p)[0].any()


def test_future_change_and_removal_do_not_affect_active_past():
 p=sample(4);p.loc[p.ticker.eq('ALRS')&p.date.eq('2000-01-02'),'jump']=1.;q=pd.DataFrame(dict(ticker=['AFLT']*2,date=pd.to_datetime(['2000-01-03','2000-01-04'])));cut=pd.Timestamp('2000-01-03');expected=a.activity(q.iloc[:1],p)
 assert expected[0][0,0]==1;changed=p.copy();changed.loc[changed.date>=cut,a.FIELDS]=1e8
 for other in (changed,p.loc[p.date<cut]):
  actual=a.activity(q.iloc[:1],other);np.testing.assert_array_equal(actual[0],expected[0]);np.testing.assert_array_equal(actual[1],expected[1])


def test_excess_hierarchical_active_maturity_no_clipping_and_nonnegative():
 p=pd.DataFrame(dict(ticker=['A','B','A','A'],date=pd.to_datetime(['2000-01-01','2000-01-01','2000-01-03','2000-01-04']),tp=pd.to_datetime(['2000-01-02','2000-01-02','2000-01-04','2000-01-05']),rv=[21.,.1,.1,.1],H152_P22=[1.]*4));x=np.zeros((4,3));x[0,0]=1
 out=a.excess(p,x,0);assert out[0]==0;assert out[2]==(20+17*(20/18))/18;assert out[1]==0
 changed=p.copy();changed.loc[changed.tp>=pd.Timestamp('2000-01-03'),'rv']=1e10;np.testing.assert_array_equal(a.excess(changed,x,0)[:3],out[:3])
 x[:]=0;np.testing.assert_array_equal(a.excess(p,x,0),0.)
 p.rv=.01;x[:,0]=1;np.testing.assert_array_equal(a.excess(p,x,0),0.)


def test_joint_six_uses_all_six_columns_and_all15_correlations():
 p=pd.DataFrame(dict(date=pd.date_range('2000-01-01',periods=4)));changes=np.array([[-1,-1,-1,-1,-1,1],[-1,-1,-1,-1,-1,-1],[1,1,1,1,1,-1],[0,0,0,0,0,0]],float)*.01;result,var=a.joint(p,np.ones(4),changes)
 assert result['any_win']==3 and result['all_win']==1;assert len([c for c in result if c.startswith('c') and c!='ceiling'])==15;assert result['oracle']==.03;assert np.isfinite(list(result.values())).all()
 short,_=a.joint(p,np.ones(4),changes[:,:3]);assert short['all_win']==2


def test_joint_constant_member_nan_pairs_and_daily_aggregation():
 p=pd.DataFrame(dict(date=pd.to_datetime(['2000-01-01','2000-01-01','2000-01-02','2000-01-02'])));changes=np.array([[1.,-1.,1.],[-1.,1.,0.],[2.,-2.,1.],[-2.,2.,2.]])*.01;r,v=a.joint(p,np.ones(4),changes);assert v[0]==v[1]==0 and v[2]>0;assert all(pd.isna(r[c]) for c in ['c12','c13','c23'])
