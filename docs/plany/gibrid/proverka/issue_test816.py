import release816 as z
import unittest
from unittest.mock import patch
import numpy as np,pandas as pd
def fake(seed):
 rng=np.random.default_rng(16)
 s=np.arange('2015-01-01','2015-02-01',dtype='datetime64[D]')
 d=np.arange('2014-12-01','2015-02-01',dtype='datetime64[D]')
 axes=[(d,rng.random(len(d))) for i in range(17)]
 F=np.ones((31,17,5));F[:,:,1]=.9
 ok=np.ones((31,17),bool);ok[10:,16]=False
 sel=ok.copy()
 i=np.nonzero(sel)[1];ct=np.bincount(i);ids=np.arange(16)
 x=rng.random((31,17,16))
 for a in range(2):
  meta=dict(branch='T',block=str(a)+'Q',h=1)
  y=np.random.default_rng(seed if a else 42).random((31,17))
  yield meta,meta,axes,s,x,F,y,None,ok,(s[np.nonzero(sel)[0]],i,x[sel]),ct,ids,a>0,sel
class Test(unittest.TestCase):
 def test_issued(self):
  support=pd.DataFrame([v[0] for v in fake(2)])
  def collect(seed):
   with patch.object(z,'seal'),patch.object(z,'load',side_effect=[pd.DataFrame({'passed':[1]}),support]),patch.object(z,'prepare',return_value=fake(seed)):
    return list(z.generate())
  a=collect(0);b=collect(1)
  for first,second in zip(a,b):np.testing.assert_equal(first[2],second[2])
  self.assertTrue((a[0][2][:,:,5:]==.9).all())
  self.assertTrue((a[1][2][:,16,5:]==.9).all())
  self.assertTrue((a[1][2][:,:,:5]==a[0][2][:,:,:5]).all())
