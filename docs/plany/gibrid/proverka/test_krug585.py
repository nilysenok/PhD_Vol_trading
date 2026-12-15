"""Independent K588 synthetics before historical reads."""
import unittest,itertools
import numpy as np
import pandas as pd
import krug585 as a
class Synthetic(unittest.TestCase):
 def event(self,c,v=None):
  x=np.full(51,np.nan);x[:len(c)]=c;w=np.ones(51) if v is None else np.r_[v,np.ones(51-len(v))]
  return a.events(x,w)
 def source(self,n=30):return pd.DataFrame(dict(ticker=['TEST']*n,date=pd.date_range('2015-01-01',periods=n),rv=np.full(n,.002),jump=np.full(n,.001)))
 def bars(self,n=30):
  stamp=[d+pd.Timedelta(minutes=m) for d in pd.date_range('2015-01-01',periods=n) for m in (600,610,620,630)]
  c=np.tile([1.,2.,1.,2.],n);return pd.DataFrame(dict(timestamp=stamp,open=c,close=c,volume=np.ones(len(c))))
 def test_no_move(self):self.assertEqual(self.event([1,1,1])['n'],0)
 def test_revisit(self):
  x=self.event([1,2,1,1,2]);self.assertEqual(x['n'],3);self.assertEqual(x['r'],2);self.assertEqual(x['flags'],[0,1,1])
 def test_gap(self):
  x=self.event([1,2,np.nan,1,2,1]);self.assertEqual(x['n'],3);self.assertEqual(x['r'],2)
 def test_no_gap_motion(self):self.assertEqual(self.event([1,np.nan,2])['n'],0)
 def test_brute(self):
  for seq in itertools.product((1.,2.,3.),repeat=5):
   x=self.event(seq);ids=[i for i in range(1,5) if seq[i]!=seq[i-1]]
   self.assertEqual(x['n'],len(ids));self.assertEqual(x['flags'],[int(seq[i] in seq[:i]) for i in ids])
 def test_constant_volume(self):
  x=self.event([1,2,1,2]);self.assertEqual(a.return_bits(x,x),[0,0,0])
 def test_missing_volume(self):
  x=self.event([1,2,1,2],[0,0,0,0]);self.assertIsNone(a.return_bits(x,x))
 def test_volume_permutation(self):
  e=self.event([1,2,1,2]);u=self.event([1,2,1,2],[1,100,1,1]);v=self.event([1,2,1,2],[1,1,100,1]);self.assertEqual(a.return_bits(e,u)[1],1);self.assertEqual(a.return_bits(e,v)[1],0)
 def test_interday_boundary(self):
  old=self.event([1,2,1]);u=self.event([1,2,3]);self.assertEqual(a.return_bits(old,u)[2],0)
  u=self.event([1,3,4]);self.assertEqual(a.return_bits(old,u)[2],1)
 def test_equal_rv(self):
  one=self.event([1,2,1]);two=self.event([1,2,4]);self.assertEqual(one['n'],two['n']);self.assertEqual(one['r'],1);self.assertEqual(two['r'],0)
 def test_scale(self):
  old=self.event([1,2,1]);u=self.event([1,2,3],[1,100,3]);z=a.return_bits(old,u)
  scaled=lambda d:{**d,'values':[v*8 for v in d['values']],'prices':{v*8 for v in d['prices']},'weights':[v*8 for v in d['weights']]}
  self.assertEqual(z,a.return_bits(scaled(old),scaled(u)))
 def test_t_and_prefix(self):
  s=self.source();b=self.bars();f=a.personal_features(s,b);self.assertTrue(f.iloc[:21].isna().all().all());np.testing.assert_array_equal(f.iloc[21:,:6],0)
  cut=pd.Timestamp('2015-01-25');p=a.personal_features(s[s.date<cut],b[b.timestamp<cut]);pd.testing.assert_frame_equal(p,f.loc[p.index],check_exact=True)
  mutate=b.copy();mutate.loc[mutate.timestamp.ge(cut),'close']*=8;z=a.personal_features(s,mutate);pd.testing.assert_frame_equal(z.loc[p.index],p,check_exact=True)
 def test_bad_date(self):
  s=self.source(60);s.date=pd.date_range(a.BAD-pd.Timedelta(days=30),periods=60);s.ticker='IRAO';b=self.bars(60);b.timestamp+=s.date.iloc[0]-pd.Timestamp('2015-01-01')
  f=a.personal_features(s,b);self.assertTrue(f.iloc[30:52].isna().all().all());self.assertTrue(f.iloc[52].notna().all())
 def test_parent(self):
  x=a.hierarchy([1.,2.,3.],[0,1,1],[1,1,1]);np.testing.assert_array_equal(x['P']['values'],x['T']['values'])
if __name__=='__main__':unittest.main()
