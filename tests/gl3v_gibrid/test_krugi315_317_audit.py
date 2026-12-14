from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit315',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi315_317.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def sample():
 return pd.DataFrame({'ticker':['A','B','A'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-04']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-06']),'state':[0,1,2],a.BASE:[1.]*3,'rv':[3.,4.,5.]})


def test_two_market_stages_even_single_group_and_zero_priors():
 p=sample();group=np.zeros(3,int);y=np.array([3.,4.,5.])
 #One mature observation by date4: A=(3+17)/18,G=(3+17*A)/18,then local.
 U=a.estimate(p,y,group,p,group,5,1.)
 A=20/18;G=(3+17*A)/18
 np.testing.assert_allclose(U,[1.,G,(3+5*G)/6])
 for prior in (0.,1.):
  empty=a.estimate(p,y,group,p,group,5,prior,np.zeros(3,bool))
  np.testing.assert_array_equal(empty,np.full(3,prior))


def test_jump_size_only_positive_no_label_clipping_and_future_mutation():
 p=sample();jump=np.array([2.,0.,1.])
 gs,V,U=a.mechanisms(p,jump,315,22)
 assert V[0][0]==1 and V[1][0]==V[2][0]==0
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 _,VV,UU=a.mechanisms(changed,np.array([2.,1e5,1e5]),315,22)
 for before,after in zip(V+U,VV+UU):np.testing.assert_array_equal(before,after)


def test_state_groups_and_stress_complete17_strict_before_query():
 p=sample()
 assert [g.tolist() for g in a.groups(p,315)]==[[0,1,0],[0,1,2],[0,0,2]]
 assert [g.tolist() for g in a.groups(p,317)]==[[0,1,2],[0,1,2],[0,0,0]]
 rows=[]
 for d,k in [('2020-01-01',0),('2020-01-02',1),('2020-01-03',3),('2020-01-04',7)]:
  for i in range(17):rows.append(dict(date=pd.Timestamp(d),ticker=str(i),rv=2.,jump=1. if i<k else 0.))
 q=pd.DataFrame({'date':pd.date_range('2020-01-01',periods=5)})
 np.testing.assert_array_equal(a.stress(pd.DataFrame(rows),q),[4,0,1,2,3])


def test_exact_tp_boundary_and_positive_size_denominator_only():
 p=sample();query=p.iloc[:1].copy();query['date']=pd.Timestamp('2020-01-03');g=np.zeros(3,int)
 for prior in (0.,1.):
  np.testing.assert_array_equal(a.estimate(p,np.array([20.,30.,40.]),g,query,np.zeros(1,int),22,prior),[prior])
 #Only first row is a mature positive-size case; zero-jump rows never dilute N.
 q=p.iloc[:1].copy();q['date']=pd.Timestamp('2020-01-10')
 actual=a.estimate(p,np.array([2.,0.,0.]),g,q,np.zeros(1,int),5,0.,np.array([True,False,False]))
 A=2/18;G=(2+17*A)/18
 np.testing.assert_allclose(actual,[(2+5*G)/6])
