import unittest,io,hashlib,copy,math
import pandas as pd,numpy as np
import svodka558_560_audit as m
import math558_560 as mathaudit

def fixture():
 ledger=[];files={}
 for (n,name),(count,field,ks) in m.DEFS.items():
  raw=pd.DataFrame([dict(zip(m.KEY,key),loss=.2+i/10000) for i,key in enumerate(sorted(m.domain(ks)))])
  b=raw.to_csv(index=False).encode();files[f'early_{n}/{name}.csv']=(raw,b);sha=hashlib.sha256(b).hexdigest()
  for row in raw.to_dict('records'):ledger.append(dict(round=n,**{k:row[k] for k in m.KEY},field=field,value=row['loss'],attempts=1,openings=0,source=f'early_{n}/{name}.csv',sha256=sha))
 return pd.DataFrame(ledger),lambda path:files[path]

class Checks(unittest.TestCase):
 def test_valid_and_zero_openings(self):
  d,read=fixture();x=m.verify_ledger(d,read);self.assertEqual(x['attempts'],648);self.assertEqual(x['openings'],0)
 def test_invalid_inputs(self):
  d,read=fixture()
  for col,value in [('openings',1),('attempts',0),('value',np.nan),('sha256','0'*64),('source','krug_559/REZ.csv'),('block','2019')]:
   bad=d.copy();bad.loc[0,col]=value
   with self.subTest(col=col),self.assertRaises(AssertionError):m.verify_ledger(bad,read)
  bad=d.copy();bad.loc[0]=bad.loc[1]
  with self.assertRaises(AssertionError):m.verify_ledger(bad,read)
 def test_absolute_gaussian_moment(self):
  for rho in (-.99,-.5,-.1,0.,.1,.5,.99):self.assertAlmostEqual(mathaudit.kappa(rho),mathaudit.angular(rho),places=11)
  self.assertEqual(mathaudit.kappa(0),1.)
  for r in (.01,.2,.9):self.assertGreater(mathaudit.kappa(r),1.);self.assertEqual(mathaudit.kappa(r),mathaudit.kappa(-r))
 def test_noise_and_nonidentification(self):
  for eta2 in (.01,.1,1.):
   x=mathaudit.moments(1.,eta2);self.assertEqual(x['A'],eta2);self.assertGreater(x['D'],0.);self.assertGreaterEqual(x['rho1'],-.5)
  positive=mathaudit.moments(1.,0.,.6,.36);self.assertLess(positive['A'],0.);self.assertGreater(positive['D'],0.)
  negative=mathaudit.moments(1.,0.,-.6,.36);self.assertGreater(negative['A'],0.);self.assertGreater(negative['D'],0.)
 def test_finite_BV_and_scenario(self):
  for n in (2,3,17,51):
   v=.7;RV=n*v;rawBV=(n-1)*v;self.assertAlmostEqual(RV-rawBV,v);self.assertAlmostEqual(n/(n-1)*rawBV,RV)
  gain=.1*(.1-math.log(1.1))-.05*(1/1.1+math.log(1.1)-1)
  self.assertEqual(format(gain,'.5f'),'0.00025')
if __name__=='__main__':unittest.main(verbosity=2)
