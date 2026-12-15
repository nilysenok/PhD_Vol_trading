"""Additional independent pre-comparison timing/decomposition checks."""
import unittest
from copy import deepcopy
from fractions import Fraction as Q
import pandas as pd
from model import *
from scoring import assess
class Extra(unittest.TestCase):
 def test_cut_physical_suffix(self):
  ds=list(pd.bdate_range('2014-06-02',periods=310));raw=pd.DataFrame([(i,d,(1+(k%17)**2)/2**20) for i in NAMES for k,d in enumerate(ds)],columns=['ticker','date','rv'])
  cut=ds[250];a,r=build(raw);lab=attach(a,r)
  b,s=build(raw.loc[raw.date.lt(cut)].copy());early=attach(b,s)
  changed=raw.copy();changed.loc[changed.date.ge(cut),'rv']=99999.;c,u=build(changed);mut=attach(c,u)
  for i in ('AFLT','IRAO','SBER'):
   m,_=fit(lab[i],cut);n,_=fit(early[i],cut);p,_=fit(mut[i],cut)
   self.assertEqual(m,n);self.assertEqual(m,p)
   self.assertEqual(predict(m,at(a,i,cut)),predict(n,at(b,i,cut)))
   self.assertEqual(predict(m,at(a,i,cut)),predict(p,at(c,i,cut)))
 def test_score_weights_shared_date(self):
  rows=[]
  for j,i in enumerate(NAMES):
   for k in range(3):
    lev={r:Q(2) for r in RULES};lev['A']=Q(1 if k==0 else 4);lev['TA']=Q(3);lev['B']=Q(3);lev['C']=Q(3);lev['TC']=Q(2)
    rows.append(dict(ticker=i,date=pd.Timestamp('2016-01-01')+pd.Timedelta(days=k),tp=pd.Timestamp('2016-02-01')+pd.Timedelta(days=k),Y=Q(k+j+1),status='ok',levels=lev,mu0=Q(5),eligible=True))
  ledger,dates,marks=assess(rows,True)
  for r in ledger:
   if r['kind']=='contrast':
    self.assertLess(abs(r['m17']-r['P']-r['J']),1e-12);self.assertLess(abs(r['m17']-r['D0']-r['residual']),1e-12)
    self.assertLess(abs(r['m17']-r['day']-r['within']),1e-12)
  self.assertEqual(len(ledger),136)
if __name__=='__main__':unittest.main(verbosity=2)
