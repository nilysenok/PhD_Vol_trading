from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit300',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi300_302.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def sample():
 return pd.DataFrame({'ticker':['A','A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06','2020-01-04']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-08','2020-01-06']),
 'C':[1.]*4,'M':[1.]*4,'L':[1.,1.,1.,1.],'f_harj':[2.,2.,2.,2.], 'D':[0.]*4,'rv':[2.,1.,2.,2.], 'w':[.75]*4,'state':[0,0,1,1]})


def test_votes_winner_tie_zero_denominator_and_bounded_fraction():
 p=sample()
 assert a.vote(p,300).tolist()==[1.,-1.,1.,1.]
 for n in (301,302):assert np.max(np.abs(a.vote(p,n)))<=1
 p['L']=p.f_harj;p['rv']=p.f_harj
 for n in (300,301,302):np.testing.assert_array_equal(a.vote(p,n),np.zeros(4))


def test_strict_maturity_same_state_and_direction():
 p=sample()
 for n in (300,301,302):
  d,u,W=a.update(p,p,n,5)
  assert W[0]==.75 and W[1]>.75 and W[2]==.75 and W[3]==.75
  changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
  dd,uu,ww=a.update(changed,p,n,5)
  np.testing.assert_array_equal(W[:2],ww[:2])
  query=p.iloc[:1].copy();query['date']=pd.Timestamp('2020-01-03')
  np.testing.assert_array_equal(a.update(p,query,n,5)[2],[.75])
