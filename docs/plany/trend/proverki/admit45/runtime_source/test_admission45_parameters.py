import sys
sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/trend45_admission_codex')
import numpy as np
import pytest
from types import SimpleNamespace
import own45_core as O
import proverka45 as P
import saved45 as S

@pytest.mark.parametrize('f,xs,ys,base',[('G45A',[42,84],[50,75],None),('G45B',[50,60],[2,4],None),('G45C',[10,20],[50,75],None)])
def test_specs(f,xs,ys,base):
 for x in xs:
  for y in ys:
   spec=P.spec_for(dict(family=f,x=x,y=y))
   assert spec==({'G45A':(x,y/100,None,None,.5,3),'G45B':(63,.75,None,None,x/100,y),'G45C':(63,.75,x,y/100,.5,3)}[f])
   assert S.name(f,x,y,'+dv').endswith('+dv')
   assert S.name(f,x,y,'+dv')[:-3]==S.name(f,x,y,'')

def db(h,l,c=None):
 return SimpleNamespace(h=np.array(h,float),l=np.array(l,float),c=np.array(c if c is not None else h,float),days=np.arange('2020-01-01','2020-01-01',dtype='datetime64[D]')+np.arange(len(h)).astype('timedelta64[D]'))

def test_overlap_known():
 b=SimpleNamespace(h=np.array([2.,2.,2.,2.]),l=np.array([1.,1.,1.,1.]),c=np.ones(4),days=np.arange('2020-01-01','2020-01-05',dtype='datetime64[D]'))
 assert np.isnan(O.overlap_values(b,'SBER',2)[:2]).all()
 assert np.array_equal(O.overlap_values(b,'SBER',2)[2:],[1.,1.])
 b.h=np.array([2.,4.,6.,8.]);b.l=np.array([1.,3.,5.,7.])
 assert np.array_equal(O.overlap_values(b,'SBER',2)[2:],[0.,0.])

def test_tail_known():
 b=SimpleNamespace(c=np.exp(-np.r_[0,np.cumsum([1.,2.,3.,4.])]),days=np.arange('2020-01-01','2020-01-06',dtype='datetime64[D]'))
 assert abs(O.tail_values(b,'SBER',4)[-1]-.9)<1e-14
