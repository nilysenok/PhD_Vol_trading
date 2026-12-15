from core742 import *
import unittest
from itertools import product
class T(unittest.TestCase):
 def test_b(self):
  for h in range(1,11):
   e=np.array(list(product([0,1],repeat=h+1)))
   f=e.copy();f[:,-2:]=e[:,-2:][:,::-1]
   a=contrast(e);b=contrast(f)
   for k in ['C','A','lo','hi']:np.testing.assert_equal(a[k],b[k])
   np.testing.assert_equal(a['P'],-b['P'])
   for j in range(h+2):
    ix=e.sum(1)==j
    assert a['L'][ix].min()==a['lo'][ix][0] and a['L'][ix].max()==a['hi'][ix][0]
 def test_wave(self):
  for m in range(2,13):
   for k in range(2,m+1):
    r=[]
    for t in combinations(range(1,m),k-1):
     p=t+(m,)
     v=waves(p)
     assert v[-1]==sum((2*j-k+1)*q for j,q in enumerate(p))
     r.append([1,1,1,0,0,*v])
    assert abs(factors(np.array(r))['W'].mean())<1.e-14
  assert waves([1,2,6,20,21,22])[:4]==(6,22,3,3)
 def test_morning(self):
  ds=np.arange('2014-11-01','2015-04-01',dtype='datetime64[D]')
  y=np.ones(len(ds))*1.e-12;y[22:44]=2.e-12
  y[42:44]=0.;y[26:28]=3.e-12
  date=ds[44]
  ax=[(ds,y)]*17
  a=morning(ax,ds[[43,44]])
  assert (a[0]==-1).all()
  np.testing.assert_equal(a[1,0],[22,42,6,0,0,2,6,1,0,1])
  assert not factors(a[1])['D'].any()
  for d,t in [(ds[ds<date],y[ds<date]),(ds,np.where(ds>=date,10.,y))]:
   np.testing.assert_equal(a,morning([(d,t)]*17,ds[[43,44]]))
  assert np.rint(1.e12*np.array([.5e-12,1.5e-12])).tolist()==[0,2]
  assert not (morning([(ds,y*0)]*17,ds[[44]])>=0).any()
 def test_calendar(self):
  ds=pd.date_range('2014-11-01','2015-04-01')
  raw=pd.concat([pd.DataFrame(dict(ticker=t,date=ds,rv=1.e-8)) for t in NAMES],ignore_index=True)
  raw=raw[~((raw.ticker=='AFLT')&(raw.date=='2015-01-19'))]
  s=ds.to_numpy(dtype='datetime64[D]')[-81:]
  ax=axis(raw);m=morning(ax,s)
  cov,t,i,v,a,q=paths(ax,s,5,m,raw)
  assert cov[3]['broken']==6 and cov[0]['paths']==len(s)-6
  assert np.all(v>t)
  assert not np.isfinite(factors(a)['W']).any()
 def test_stats(self):
  x=np.array([0.,2.,-1.,1.])
  s=np.array([1,1,2,3]);v=np.array([2,3,3,4]);i=np.array([0,1,0,1])
  y=contrast(np.array([[0,1],[1,1],[0,0],[1,0]]))
  z=moment(s,i,v,x,y,np.arange(4),'F',1)
  assert z['days']==3 and z['daysC']==0 and abs(z['x']-1/3)<1.e-12
  assert moment(s,i,v,x,y,np.array([],int),'F',1)['flag']==0
if __name__=='__main__':unittest.main()
