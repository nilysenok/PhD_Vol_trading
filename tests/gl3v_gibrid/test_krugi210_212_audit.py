"""Independent causal multiscale feature contracts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit210',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi210_212.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def test_positive_rv_coverage_and_jump_constraints():
 rows=[]
 for day,count in [('2020-01-01',12),('2020-01-02',11)]:
  for i in range(count):rows.append(dict(ticker=str(i),date=pd.Timestamp(day),rv=20.,jump=[np.nan,-3.,100.][i%3]))
 p=a.components(pd.DataFrame(rows))
 assert len(p)==12 and p.date.eq(pd.Timestamp('2020-01-01')).all()
 ordered=p.assign(order=p.ticker.astype(int)).sort_values('order')
 np.testing.assert_array_equal(ordered.c,[20,20,1]*4)
 np.testing.assert_array_equal(ordered.j,[0,0,19]*4)
 np.testing.assert_array_equal(p.m,np.full(12,20.))

def fixture():
 return pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-03','2020-02-01']),'c':[2.,6.,100.],'j':[0.,2.,100.],'m':[1.,2.,50.]})

def test_strict_dates_and_ewm_first_value():
 h=fixture();q=pd.DataFrame({'ticker':['A','A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-04','2020-01-04'])})
 for n in (210,211,212):
  x=a.features(h,q,n);np.testing.assert_array_equal(x[[0,1,3]],np.zeros((3,3)))
  np.testing.assert_array_equal(x,a.features(h.iloc[:2],q,n))
 c5=2+(6-2)/3;c63=2+(6-2)/32
 np.testing.assert_allclose(a.features(h,q,210)[2,0],np.log(c5/c63),atol=1e-15)

def test_jump_denominator_and_independent_spans():
 h=fixture().iloc[:2];q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-04')]})
 denominator=2+4/32
 np.testing.assert_allclose(a.features(h,q,211),[[np.log1p((4/(k+1))/denominator) for k in (5,22,63)]])
 np.testing.assert_allclose(a.features(h,q,212),[[np.log((2+2/(k+1))/(2+2/253)) for k in (5,22,63)]])

def test_future_mutation_with_fixed_queries_and_training():
 h=fixture();q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-04')]})
 changed=h.copy();changed.loc[2,['c','j','m']]=1e20
 for n in (210,211,212):np.testing.assert_array_equal(a.features(h,q,n),a.features(changed,q,n))
 t=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-02','2020-01-04']),'rv':[2.,8.],'H152_P22':[1.,1.]})
 X=np.array([[1.,2.,3.],[100.,100.,100.]]);Q=np.array([[1.,2.,3.]])
 B,b=a.core.regression(t,X,q,Q,5);z,c=a.core.regression(t.iloc[:1],X[:1],q,Q,5)
 np.testing.assert_array_equal(B,z);np.testing.assert_array_equal(b,c)

def test_dividends_not_multiplied_by_extra_B():
 p=pd.DataFrame({'M':[3.],'w':[.25],'f_harj':[2.],'L':[10.],'D':[5.],'C':[2.]})
 np.testing.assert_allclose(a.apply.forecast(p,[np.log(2)]),[106.])
