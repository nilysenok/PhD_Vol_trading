from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked390',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi390_392.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def moments():return pd.DataFrame(dict(normal0=[1.,1.],normal=[2.,4.],prob0=[.5,.4],sizeJ0=[.4,.5],prob=[.25,.7],sizeJ=[.8,.7]))


def test_path_switches_common_background_and_direct_ratio():
 p=moments();C=p.normal0.to_numpy();base=C+p.prob0*p.sizeJ0
 for rule in a.RULES[390]:
  x,B,T=a.paths(p,rule);np.testing.assert_array_equal(x[:,0],0.);np.testing.assert_array_equal(T[:,0],base);np.testing.assert_array_equal(T[:,1],base)
  if rule=='P5':expected=C+p.prob*p.sizeJ0;np.testing.assert_array_equal(x[:,2],0.)
  elif rule=='P63':expected=C+p.prob0*p.sizeJ;np.testing.assert_array_equal(x[:,1],0.)
  else:expected=C+p.prob*p.sizeJ
  np.testing.assert_array_equal(T[:,3],expected);np.testing.assert_allclose(B,np.clip(np.log(expected/base),-np.log(2),np.log(2)))
  changed=p.copy();changed.normal=1e9;xx,BB,TT=a.paths(changed,rule)
  np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(B,BB);np.testing.assert_array_equal(T,TT)


def test_no_jumps_identity_despite_conditional_normal_change():
 p=moments();p[['prob0','prob','sizeJ0','sizeJ']]=0.
 for rule in a.RULES[390]:
  x,B,T=a.paths(p,rule);np.testing.assert_array_equal(x,0.);np.testing.assert_array_equal(B,0.);np.testing.assert_array_equal(T,np.repeat(p.normal0.to_numpy()[:,None],4,axis=1))


def test_individual_disabled_paths_and_exact_cancellation():
 p=moments();p.prob=p.prob0;np.testing.assert_array_equal(a.paths(p,'P5')[1],0.)
 p=moments();p.sizeJ=p.sizeJ0;np.testing.assert_array_equal(a.paths(p,'P63')[1],0.)
 p=moments().iloc[:1];x,B,T=a.paths(p,'P22');assert T[0,0]==T[0,3];np.testing.assert_array_equal(x.sum(axis=1),0.);np.testing.assert_array_equal(B,0.);assert np.any(x!=0)


def test_output_clip_does_not_clip_channels():
 p=moments();p.prob=1.;p.sizeJ=1000.
 x,B,T=a.paths(p,'P22');assert np.max(x.sum(axis=1))>np.log(2);np.testing.assert_array_equal(B,np.log(2));np.testing.assert_allclose(x.sum(axis=1),np.log(T[:,3]/T[:,0]))


def test_phase_thresholds_cold_stale_and_future_rows():
 d=pd.date_range('2014-01-01',periods=3);g=pd.DataFrame(dict(D1=[1e-12,2e-12,5.],D2=[-1.,1.,-5.],D3=[0.,-1.,5.]),index=d);query=pd.DataFrame(dict(ticker=['A']*4,date=pd.to_datetime(['2014-01-01','2014-01-02','2014-01-03','2014-01-12'])))
 phase,date=a.old.phase_state(query,1,{'A':g});np.testing.assert_array_equal(phase,[8,0,3,8]);assert pd.isna(date[0]) and date[-1]==np.datetime64('2014-01-03')
 changed=g.copy();changed.loc[changed.index>='2014-01-03']=100.;p2,d2=a.old.phase_state(query.iloc[:3],1,{'A':changed});np.testing.assert_array_equal(phase[:3],p2);np.testing.assert_array_equal(date[:3],d2)


def test_hierarchical_315_maturity_and_fixed_k22_all_fields():
 h=pd.DataFrame(dict(ticker=['A','B','A','B','A'],date=pd.date_range('2000-01-01',periods=5),tp=pd.date_range('2000-01-02',periods=5),rv=[1.,2.,3.,1.,2.],phase=[0,1,0,1,0],**{a.BASE:np.ones(5)}));jump=np.array([0.,1.,.5,0.,.2]);query=h.copy();future=h.tp.ge('2000-01-04');modified=h.copy();modified.loc[future,'rv']=1e10;j2=jump.copy();j2[future]=1e9;mask=h.date.le('2000-01-04')
 first=a.old.mechanisms(h,jump,387,22);second=a.old.mechanisms(modified,j2,387,22)
 for fields1,fields2 in zip(first[1:],second[1:]):
  for x,y in zip(fields1,fields2):np.testing.assert_array_equal(x[mask],y[mask])
 #With no mature outcomes at first query, normal prior1 and frequency/size0.
 np.testing.assert_array_equal([x[0] for x in first[1]],[1.,0.,0.]);np.testing.assert_array_equal([x[0] for x in first[2]],[1.,0.,0.])
 #First available target on Jan3: equality tp==query Jan2 remains excluded.
 np.testing.assert_array_equal([x[1] for x in first[1]],[1.,0.,0.])
