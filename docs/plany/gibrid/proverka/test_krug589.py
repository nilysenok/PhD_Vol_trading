"""Independent K592 tests before history; no panel reads."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import krug589 as a
class Synthetic(unittest.TestCase):
 def hist(self):
  names=list(sorted(a.TICKERS));return pd.DataFrame(dict(ticker=[names[0],names[0],names[1]],tp=pd.to_datetime(['2015-02-01','2015-02-01','2015-02-02']),h=[1]*3,k=[5]*3,side=[1]*3,lo=[.2,.2,2.],hi=[.4,.4,3.]))
 def test_project(self):
  np.testing.assert_array_equal(a.project([2,.5,1,2,.5],[1.2,.7,.5,.5,.5],[1.4,.8,2,2,2]),[1.2,.8,1,1,1])
 def test_endpoints(self):
  np.testing.assert_array_equal(a.project([2,.5],[3,.1],[4,.3]),[2,.5])
 def test_neutral(self):
  np.testing.assert_array_equal(a.project([1.,np.exp(5e-13)],[2,2],[3,3]),[1,1])
 def test_bounds(self):
  for r in (.1,.9,1,1.1,10):
   for x,y in ((.1,.2),(.5,2),(2,3)):
    m=float(a.project(r,x,y));self.assertGreaterEqual(m,min(1,r));self.assertLessEqual(m,max(1,r))
    risk=lambda t,z:z*(1/t-1)+np.log(t)
    center=max(risk(m,x),risk(m,y))
    for t in (min(1,r),max(1,r)):self.assertLessEqual(center,max(risk(t,x),risk(t,y))+1e-14)
 def test_empty(self):
  h=self.hist().iloc[:0];b=a.intervals(h,'2015-01-01');self.assertEqual(len(b),306)
  for row in b.values():self.assertEqual(row['n'],0);self.assertEqual([row[x] for x in ('aI','bI','aG','bG','aD','bD')],[1.]*6)
 def validhist(self):
  h=self.hist();h.loc[1,'tp']=pd.Timestamp('2015-02-02');return h
 def test_group_equal_names(self):
  h=self.validhist();b=a.intervals(h,'2015-04-01');first,second=sorted(a.TICKERS)[:2]
  own=b[1,5,first,1];other=b[1,5,second,1]
  self.assertEqual(own['others'],1);self.assertEqual(own['aG'],(.4+22*other['aI'])/24);self.assertEqual(other['aG'],(2+22*own['aI'])/23)
 def test_no_self(self):
  h=self.validhist().iloc[:2];first=sorted(a.TICKERS)[0];b=a.intervals(h,'2015-04-01')[1,5,first,1];self.assertEqual(b['others'],0);self.assertEqual(b['aG'],b['aI'])
 def test_dates(self):
  h=self.validhist();b=a.intervals(h,'2015-04-01')[1,5,sorted(a.TICKERS)[0],1];self.assertEqual(b['dates'],2);self.assertEqual(b['aD'],(22+.2+1.1)/24)
 def test_duplicate(self):
  with self.assertRaises(AssertionError):a.intervals(self.hist(),'2015-04-01')
 def test_future(self):
  h=self.validhist();now=a.intervals(h,'2015-02-02');future=h.copy();future.loc[future.tp.ge('2015-02-02'),['lo','hi']]=99999
  self.assertEqual(now,a.intervals(future,'2015-02-02'));self.assertEqual(now,a.intervals(h[h.tp.lt('2015-02-02')],'2015-02-02'))
 def test_zero(self):
  h=self.validhist();h[['lo','hi']]=0.;b=a.intervals(h,'2015-04-01')[1,5,sorted(a.TICKERS)[0],1];self.assertEqual(b['aI'],22/24);self.assertEqual(b['aI'],b['bI'])
 def test_cold_recipient(self):
  h=self.validhist();name=sorted(a.TICKERS)[2];b=a.intervals(h,'2015-04-01')[1,5,name,1];self.assertEqual(b['n'],0);self.assertEqual(b['aG'],sum([22.4/24,24/23])/2)
 def test_archive_quarters(self):
  p=pd.DataFrame(dict(ticker=[sorted(a.TICKERS)[0]]*3,date=pd.to_datetime(['2015-01-02','2015-03-30','2015-04-01']),tp=pd.to_datetime(['2015-01-05','2015-04-02','2015-04-06']),h=[1]*3,B=[1.]*3,rv=[0.,2.,3.],A5=[1.]*3,A22=[2.]*3))
  calls=[]
  def fit(frame,cut):calls.append(cut);return None
  def predict(q,model):
   one=np.ones((len(q),3));return one*2,np.ones(len(q)),np.ones(len(q)),one,one,np.ones_like(one,bool)
  with patch.object(a,'source_fit',fit),patch.object(a,'source_predict',predict):
   hist=a.archive(p,'2015-04-01');self.assertEqual(calls,[pd.Timestamp('2015-01-01')]);self.assertEqual(len(hist),6)
   z=a.intervals(hist,'2015-04-01')[1,5,sorted(a.TICKERS)[0],1];self.assertEqual(z['n'],1);self.assertEqual(z['sl'],0.)
if __name__=='__main__':unittest.main()
