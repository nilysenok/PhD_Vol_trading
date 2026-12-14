"""Independent conditional gradients, maturity and dividend preservation."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit228',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi228_230.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def panel():
 return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-03']*3),'tp':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-01']),'state':[1,1,2],'rv':[2.,100.,8.],a.BASE:[1.,1.,1.],'C':[1.]*3,'M':[1.]*3,'f_harj':[2.]*3,'L':[1.]*3,'w':[.25]*3,'D':[5.]*3})

def test_state_bit_groups_and_complete_state():
 p=pd.DataFrame({'state':np.arange(8)})
 np.testing.assert_array_equal(a.groups(p,228),[0,1,0,1,0,1,0,1])
 np.testing.assert_array_equal(a.groups(p,229),[0,0,2,2,0,0,2,2])
 np.testing.assert_array_equal(a.groups(p,230),np.arange(8))

def test_group_separation_own_shrink_and_strict_equal_tp():
 p=panel();q=p.iloc[:1].copy();S,d,u,W=a.update(p,q,228,5)
 np.testing.assert_allclose(d,[1/18]);np.testing.assert_allclose(u,[(1+5/18)/6]);np.testing.assert_allclose(W,.25+u)
 for v,z in zip(a.update(p.iloc[[0,2]],q,228,5),(S,d,u,W)):np.testing.assert_array_equal(v,z)

def test_cold_weight_and_no_recursive_update():
 p=panel();q=p.iloc[:1].copy();q.date=pd.Timestamp('2019-12-31')
 S,d,u,W=a.update(p,q,230,22)
 np.testing.assert_array_equal(d,[0.]);np.testing.assert_array_equal(u,[0.]);np.testing.assert_array_equal(W,q.w)
 changed=p.copy();changed['Wnew']=1.;changed['H228_P5']=100.
 for x,y in zip(a.update(p,q,228,5),a.update(changed,q,228,5)):np.testing.assert_array_equal(x,y)

def test_gradient_uses_full_base_and_clips_weight():
 p=panel().iloc[:1].copy();p.f_harj=101.;p.rv=100.;q=p.copy();q.w=1.
 _,d,u,W=a.update(p,q,228,5)
 np.testing.assert_allclose(d,[(100*7)/(17+10000)])
 assert W[0]==1 and u[0]>0

def test_only_weight_changes_dividend_fixed():
 p=panel().iloc[:1]
 np.testing.assert_allclose(a.forecast(p,[0.]),[6.]);np.testing.assert_allclose(a.forecast(p,[1.]),[7.])
