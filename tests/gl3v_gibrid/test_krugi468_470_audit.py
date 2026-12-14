from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked468',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi468_470.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[f'T{i:02}' for i in range(17)]

def sample(count=6):
 r=np.full((17,51),.01);r[:count,20]=.5;return r

def frame(r):return pd.concat([pd.DataFrame(dict(ticker=t,timestamp=pd.date_range('2019-01-01 10:00',periods=51,freq='10min'),r=r[i])) for i,t in enumerate(U)],ignore_index=True)

def test_49_triples_constant_and_strict_threshold_boundary():
 r=np.full((17,51),.125);constant=np.pi/(6-4*np.sqrt(3)+np.pi)
 np.testing.assert_array_equal(a.variance(r),np.full(17,constant*.125**2))
 varying=(np.arange(1.,52.)/64)[None,:];expected=constant*np.mean((np.arange(2.,51.)/64)**2)
 np.testing.assert_array_equal(a.variance(varying),[expected])
 square=np.array([[1.,np.nextafter(1.,2.),0.],[4.,5.,3.]])
 np.testing.assert_array_equal(a.exceeds(square,np.array([1.,4.])),[[False,True,False],[False,True,False]])
 np.testing.assert_array_equal(a.variance(np.zeros((17,51))),0.)


def test_synchronous_categories_and_one_bar_shift():
 r=sample(6);L=9*a.variance(r)
 for n in (468,469):np.testing.assert_array_equal(a.moments(r,L,n)[:,1:],0.)
 q=a.moments(r,L,470);np.testing.assert_array_equal(q[:6,1],1/51);assert (q[:6,2]>0).all()
 shifted=r.copy();shifted[5,20]=.01;shifted[5,21]=.5;limit=9*a.variance(shifted)
 np.testing.assert_array_equal(a.moments(shifted,limit,470)[:,1:],0.)
 group=a.moments(shifted,limit,469);np.testing.assert_array_equal(group[:5,1],1/51);assert group[5,1]==0.
 single=a.moments(shifted,limit,468);assert single[5,1]==1/51 and single[:5,1].sum()==0.


def test_zero_V_removed_before_count13_and_missing_grid():
 r=sample(5);r[16]=0.;r[16,20]=.5;assert a.variance(r)[16]==0.
 group=a.daily(frame(r),469,U);mass=a.daily(frame(r),470,U);assert len(group)==16 and U[16] not in set(group.ticker);assert group.Pday.gt(0).sum()==5;np.testing.assert_array_equal(mass.Pday,0.)
 r=sample(5);r[12:]=0.;assert a.daily(frame(r),468,U).empty
 r=sample(5);r[13:]=0.;p=frame(r);p=p.loc[~(p.ticker.eq(U[0])&p.timestamp.eq(pd.Timestamp('2019-01-01 10:00')))];assert a.daily(p,469,U).empty
 assert a.daily(frame(np.zeros((17,51))),470,U).empty


def test_permutation_and_common_ordinary_C():
 r=sample(4);perm=np.random.default_rng(42).permutation(17);L=9*a.variance(r)
 reference=None
 for n in (468,469,470):
  q=a.moments(r,L,n);np.testing.assert_array_equal(a.moments(r[perm],L[perm],n),q[perm])
  if reference is None:reference=q[:,0]
  else:np.testing.assert_array_equal(q[:,0],reference)


def test_weighted_sizes_and_disjoint63_plus_h():
 long=np.column_stack([np.full(63,2.),np.r_[np.zeros(61),1/51,3/51],np.r_[np.zeros(61),2.,4.]])
 short=np.column_stack([np.full(5,6.),np.array([1,2,0,3,4])/51,np.array([1.,2.,0.,3.,4.])])
 np.testing.assert_allclose(a.average(long),[2.,4/(63*51),3.5],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.average(short),[6.,2/51,3.],rtol=1e-12,atol=1e-14)
 expected=np.array([.5,(2-4/63)/51,-.5/(6.5+2/51)])
 np.testing.assert_allclose(a.contrast(short,long),expected,rtol=1e-12,atol=1e-14)
 days=pd.date_range('2019-01-01',periods=68);p=pd.DataFrame(np.vstack([long,short]),columns=['Cday','Pday','Sday']).assign(ticker='A',date=days)
 q=pd.DataFrame(dict(ticker=['A','A'],date=[days[-1],days[-1]+pd.Timedelta(days=1)]));x,d=a.query_features(q,p,5);np.testing.assert_array_equal(x[0],0.);assert pd.isna(d[0]);np.testing.assert_allclose(x[1],expected,rtol=1e-12,atol=1e-14);assert d[1]==np.datetime64(days[-1])
 np.testing.assert_array_equal(a.contrast(np.zeros((5,3)),np.zeros((63,3))),0.)


def test_future_and_freshness_boundary():
 days=pd.date_range('2019-01-01',periods=90);i=np.arange(90);P=(i%3)/51;p=pd.DataFrame(dict(ticker='A',date=days,Cday=i+1.,Pday=P,Sday=np.where(P>0,1+i%7,0.)));cut=days[80];other=p.copy();other.loc[other.date.ge(cut),['Cday','Sday']]*=1000
 q=pd.DataFrame(dict(ticker=['A'],date=[cut]));x,d=a.query_features(q,p,5);y,e=a.query_features(q,other,5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0)
 latest=days[-1];q=pd.DataFrame(dict(ticker=['A','A'],date=[latest+pd.Timedelta(days=7),latest+pd.Timedelta(days=8)]));x,d=a.query_features(q,p,5);assert np.any(x[0]!=0);np.testing.assert_array_equal(x[1],0.);assert d[0]==d[1]==np.datetime64(latest)


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
