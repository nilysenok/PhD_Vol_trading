from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit321',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi321_323.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_own_control_and_channel_specific_neighbor_groups():
 p=pd.DataFrame({'E':[0.,.1,.5,1.],'state':[0,1,2,7]})
 assert [g.tolist() for g in a.groups(p,322)]==[[0,0,0,0],[0,3,4,5],[0,0,2,2]]
 assert [g.tolist() for g in a.groups(p,323)]==[[0,0,0,0],[0,1,0,1],[0,4,10,10]]
 p['E']=0.
 assert [g.tolist() for g in a.groups(p,321)]==[[0,0,0,0],[0,1,0,1],[0,0,2,2]]


def test_three_channel_sum_with_negative_interaction_and_no_normal_channel():
 p=pd.DataFrame({'normal':[1.,2.,3.],'normal0':[1.,2.,3.],
 'prob':[.3,.1,0.],'prob0':[.2,.2,0.],'sizeJ':[2.,3.,1.],'sizeJ0':[1.,1.,0.]})
 parts=a.channel_parts(p)
 np.testing.assert_allclose(parts,[[.1,.2,.1],[-.1,.4,-.2],[0.,0.,0.]])


def test_normal_unconditional_and_future_outcomes_isolated():
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-08']),'state':[0,1,2],a.BASE:[1.]*3,
 'rv':[3.,4.,5.],'E':[0.,.2,.7]})
 for n in (322,323):
  _,values,unconditional=a.mechanisms(p,np.array([2.,0.,1.]),n,22)
  np.testing.assert_array_equal(values[0],unconditional[0])
  changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
  _,other,ou=a.mechanisms(changed,np.array([2.,1e5,1e5]),n,22)
  for x,y in zip(values+unconditional,other+ou):np.testing.assert_array_equal(x[:2],y[:2])


def test_contrast_uses_four_models_and_keeps_interaction_sign():
 s=importlib.util.spec_from_file_location('contrast',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/contrast321_323.py')
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 np.testing.assert_allclose(m.contrasts(.35,.4,.3,.45),[-.1,.05,0.])
 np.testing.assert_allclose(m.contrasts(.3,.4,.3,.45),[-.1,.05,-.05])
