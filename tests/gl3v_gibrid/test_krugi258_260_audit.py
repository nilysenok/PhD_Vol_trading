"""Calendar learning only from mature disagreements, immutable queries."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit258',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi258_260.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def panel():
 return pd.DataFrame({'ticker':['A','B','A'],'date':pd.to_datetime(['2020-01-03']*3),'tp':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-03']),'rv':[2.,3.,100.],a.BASE:[1.]*3,'C':[1.]*3,'D':[0.]*3,'M':[1.]*3,'w':[.25]*3,'f_harj':[1.]*3,'L':[1.]*3})

def test_disagreement_only_and_tanh_centered_losses():
 p=panel();j=np.array([[0,1,0,0],[1,1,1,1],[0,2,0,0.]])
 t=a.loss_history(p,j);assert len(t)==2 and t.ticker.eq('A').all()
 f=1+.75*j[0];r=2/f;loss=r-1-np.log(r)
 np.testing.assert_allclose(t.iloc[0][['v0','v1','v2','v3']].to_numpy(float),np.tanh(loss-loss.mean()))

def test_prior_and_strict_maturity_with_fixed_query():
 p=panel();j=np.array([[0,1,0,0],[0,0,1,0],[0,2,0,0.]])
 q=p.iloc[:1].copy();q.date=pd.Timestamp('2019-12-31')
 for n in (258,259,260):np.testing.assert_array_equal(a.update(p,j,q,n,5),a.PRIOR[None,:])
 q.date=pd.Timestamp('2020-01-03')
 for n in (258,259,260):np.testing.assert_array_equal(a.update(p,j,q,n,5),a.update(p.iloc[:2],j[:2],q,n,5))

def test_three_shrink_formulas_and_leave_own_out():
 p=panel();j=np.array([[0,1,0,0],[0,0,1,0],[0,2,0,0.]])
 q=p.iloc[:1];t=a.loss_history(p.iloc[:2],j[:2]);local=t.iloc[0][['v0','v1','v2','v3']].to_numpy(float);other=t.iloc[1][['v0','v1','v2','v3']].to_numpy(float)
 for n,v in [(258,local/6),(259,(local+5*(local+other)/19)/6),(260,(local+5*other/18)/6)]:
  expected=a.PRIOR*np.exp(-v);expected/=expected.sum()
  np.testing.assert_allclose(a.update(p,j,q,n,5),expected[None,:])

def test_equal_calendars_and_no_event_remain_exactly_previous():
 p=panel();p.D=[.75,0.,.75];p[a.BASE]=[1.75,1.,1.75]
 j=np.array([[1,1,1,1],[0,0,0,0],[1,1,1,1.]])
 D,F=a.apply(p,j,np.tile([0,0,0,1.],(3,1)))
 np.testing.assert_array_equal(D,p.D);np.testing.assert_array_equal(F,p[a.BASE])
