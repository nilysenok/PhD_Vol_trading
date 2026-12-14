"""Independent date-cluster reliability versus explicit dated impulses."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit378',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi378_380.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def fixture():
 p=pd.DataFrame({'ticker':['A','B','A','C','B','A','C'],'tp':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-02','2020-01-02','2020-01-03','2020-01-04','2020-01-04']),'rv':[1.2,.7,1.4,1.1,.8,1.6,.6],a.BASE:1.})
 X=np.array([[1,.5,0],[.5,0,.2],[0,1,.3],[.2,.7,1],[1,.2,.1],[.5,.4,.8],[.8,1,.3]])
 q=pd.DataFrame({'ticker':['A','B','C','A'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-04','2020-01-05'])});Q=np.array([[1,.2,.1],[.3,.5,1],[.8,1,.4],[1,.7,.5]])
 return p,X,q,Q

def direct(p,X,q,Q,k):
 out=[];y=np.clip(p.rv/p[a.BASE],.125,8).to_numpy()-1
 for row,x in zip(q.itertuples(),Q):
  past=p.tp.lt(row.date).to_numpy();own=past&p.ticker.eq(row.ticker).to_numpy()
  G=17*np.eye(3)+X[past].T@X[past];L=k*np.eye(3)+X[own].T@X[own]
  g=(X[past]*y[past,None]).sum(axis=0);v=(X[own]*y[own,None]).sum(axis=0)
  beta=np.linalg.solve(L,v+k*np.linalg.solve(G,g));r=np.linalg.solve(L,x);c=k*np.linalg.solve(G,r)
  global_imp=[];local_imp=[]
  for date in sorted(p.loc[past,'tp'].unique()):
   at=past&p.tp.eq(date).to_numpy();ai=at&p.ticker.eq(row.ticker).to_numpy()
   global_imp.append(c@np.sum(X[at]*y[at,None],axis=0));local_imp.append(r@np.sum(X[ai]*y[ai,None],axis=0))
  gp=np.array(global_imp);lp=np.array(local_imp)
  vg=np.sum(gp*gp);vl=np.sum(lp*lp);vc=2*np.sum(gp*lp);W=np.sum((gp+lp)**2);z=x@beta
  u=z*z/(z*z+W) if z*z+W else 0
  out.append([z,u,vg,vl,vc,W,*list(beta*u)])
 return np.array(out)

def test_direct_dated_sum_with_missing_paper_and_ties():
 p,X,q,Q=fixture()
 for k in (5,22,63):
  own=a.reliable(p,X,q,Q,k);expected=direct(p,X,q,Q,k)
  got=np.column_stack([own[c] for c in ('z','u','vg','vl','vc','W')]+[own['beta']])
  np.testing.assert_allclose(got,expected,rtol=1e-12,atol=1e-14)
  assert (own['u']>=0).all() and (own['u']<=1).all()

def test_common_and_own_same_impulse_cross_term():
 p=pd.DataFrame({'ticker':['A'],'tp':pd.to_datetime(['2020-01-01']),'rv':[2.],a.BASE:[1.]});X=np.array([[1.,0,0]])
 q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-01-02'])});r=a.reliable(p,X,q,X,22)
 assert r['vc'][0]>0
 np.testing.assert_allclose(r['vc'],2*np.sqrt(r['vg']*r['vl']),rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(r['W'],r['z']**2,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(r['u'],.5,rtol=1e-12,atol=1e-14)

def test_seventeen_simultaneous_rows_are_one_dated_impulse():
 p=pd.DataFrame({'ticker':[str(i) for i in range(17)],'tp':pd.to_datetime(['2020-01-01']*17),'rv':2.,a.BASE:1.})
 X=np.tile([1.,0,0],(17,1));q=pd.DataFrame({'ticker':['0'],'date':pd.to_datetime(['2020-01-02'])})
 result=a.reliable(p,X,q,X[:1],22)
 np.testing.assert_allclose(result['W'],result['z']**2,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(result['u'],.5,rtol=1e-12,atol=1e-14)

def test_negative_cross_and_direct_nonnegative_energy():
 p=pd.DataFrame({'ticker':['A','B'],'tp':pd.to_datetime(['2020-01-01']*2),'rv':[.5,2.],a.BASE:1.});X=np.array([[1.,0,0],[1.,0,0]])
 q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-01-02'])});r=a.reliable(p,X,q,X[:1],22)
 assert r['vc'][0]<0 and r['W'][0]>=0
 np.testing.assert_allclose(r['W'],r['z']**2,rtol=1e-12,atol=1e-14)

def test_empty_history_and_zero_query():
 p,X,q,Q=fixture();own=a.reliable(p.iloc[:0],X[:0],q,Q,22)
 for c in ('z','u','vg','vl','vc','W','B'):np.testing.assert_array_equal(own[c],0.)
 own=a.reliable(p,X,q,np.zeros_like(Q),22)
 for c in ('z','u','vg','vl','vc','W','B'):np.testing.assert_array_equal(own[c],0.)

def test_strict_maturity_full_fixed_queries_and_future_mutation():
 p,X,q,Q=fixture();q=q.iloc[1:2].reset_index(drop=True);Q=Q[1:2]
 original=a.reliable(p,X,q,Q,22);future=p.tp.ge(q.date.iloc[0]).to_numpy();changed=p.copy();changed.loc[future,'rv']=8.;XX=X.copy();XX[future]*=1e6
 after=a.reliable(changed,XX,q,Q,22);drop=a.reliable(p.loc[~future].reset_index(drop=True),X[~future],q,Q,22)
 for name in ('z','u','vg','vl','vc','W','B','beta'):
  np.testing.assert_array_equal(original[name],after[name]);np.testing.assert_array_equal(original[name],drop[name])

def test_card_original_slopes_before_clip_and_energy_grouping():
 p,X,q,Q=fixture();own=a.reliable(p,X,q,Q,22)
 _,beta=a.core.regression(p,X,q,Q,22)
 np.testing.assert_allclose(own['z'],np.sum(Q*beta,axis=1),rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(own['beta'],beta*own['u'][:,None],rtol=1e-12,atol=1e-14)

def test_decimal_direct_energy_with_strong_opposite_cancellation():
 path=Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug378_precision.py'
 spec=importlib.util.spec_from_file_location('precision378',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 p=pd.DataFrame({'ticker':['A','B','A'],'date':pd.to_datetime(['2019-12-31','2019-12-31','2020-01-02']),'tp':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-03']),'rv':[.5,3.4001,1.],a.BASE:1.})
 X=np.tile([1.,0,0],(3,1));value=module.exact(p,X,2,5)
 assert value['u']==.5 and value['target_dates']==1
 assert 0<value['W']<=.01*(value['vg']+value['vl'])
 np.testing.assert_allclose(value['W'],value['z']**2,rtol=4*np.finfo(float).eps,atol=0.)

def test_no_real_read_before_round_admission():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for published REZ'):a.forecasts('full',1,378)
