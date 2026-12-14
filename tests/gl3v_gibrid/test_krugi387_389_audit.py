from pathlib import Path
import importlib.util
import pandas as pd
import numpy as np
s=importlib.util.spec_from_file_location('audit387',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi387_389.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_phase_bits_threshold_zero_and_opposite_signs():
 dates=pd.bdate_range('2020-01-01',periods=3)
 g=pd.DataFrame({'D1':[0.,1e-12,1.],'D2':[2e-12,-1.,-1.],'D3':[-1.,np.nextafter(1e-12,np.inf),2.]},index=dates)
 query=pd.DataFrame({'ticker':['A']*3,'date':dates+pd.Timedelta(days=1)})
 phase,source=a.phase_state(query,1,{'A':g})
 np.testing.assert_array_equal(phase,[2,4,5]);np.testing.assert_array_equal(source,dates.to_numpy())
 future=g.copy();future.iloc[2]=100
 q=query.iloc[:2];np.testing.assert_array_equal(a.phase_state(q,1,{'A':g})[0],a.phase_state(q,1,{'A':future})[0])


def test_unknown_phase8_preserves_source_and_valid_zero_means_are_phase0():
 dates=pd.bdate_range('2020-01-01',periods=3);g=pd.DataFrame(np.zeros((3,3)),columns=['D1','D2','D3'],index=dates)
 q=pd.DataFrame({'ticker':['A']*4,'date':[dates[0],dates[0]+pd.Timedelta(days=1),dates[2]+pd.Timedelta(days=1),dates[-1]+pd.Timedelta(days=8)]})
 phase,source=a.phase_state(q,2,{'A':g});np.testing.assert_array_equal(phase,[8,8,0,8])
 assert pd.isna(source[0]) and source[1]==dates[0] and source[-1]==dates[-1]


def sample():
 return pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[100.,4.,5.],a.BASE:[1.]*3,'phase':[0,1,2]})


def test_unclipped_labels_zero_jump_and_strict_future_maturity():
 p=sample();jump=np.zeros(3)
 for k in (5,22,63):
  gs,V,U=a.mechanisms(p,jump,387,k)
  for group in gs:np.testing.assert_array_equal(group,p.phase)
  assert U[0][1]>8 #rv/F100 is not training-clipped to8.
  assert V[0][1]!=U[0][1] #The query's group differs; correction is nonzero.
  for part in (V[1],V[2],U[1],U[2]):np.testing.assert_array_equal(part,np.zeros(3))
  changed=p.copy();future=changed.tp.ge('2020-01-04');changed.loc[future,'rv']*=1e6;changed.loc[changed.date.gt('2020-01-04'),'phase']=4
  _,other,uu=a.mechanisms(changed,np.zeros(3),387,k)
  for x,y in zip(V+U,other+uu):np.testing.assert_array_equal(x[:2],y[:2])


def test_sequential_log_decomposition_ties_and_direct_clip():
 p=pd.DataFrame({'normal0':[1.,1.],'prob0':[.5,.5],'sizeJ0':[2.,2.],
                 'normal':[1.5,20.],'prob':[.25,.25],'sizeJ':[2.,2.]})
 x,B=a.log_channels(p)
 assert x[0,0]>0 and x[0,1]<0
 assert x[0,0]+x[0,1]+x[0,2]==0 and B[0]==0
 assert x[1].sum()>np.log(2) and B[1]==np.log(2)
 np.testing.assert_allclose(x.sum(axis=1),np.log((p.normal+p.prob*p.sizeJ)/(p.normal0+p.prob0*p.sizeJ0)),rtol=1e-12,atol=1e-14)
