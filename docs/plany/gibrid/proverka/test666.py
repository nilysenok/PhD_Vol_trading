from core666 import *
from test664 import Wait,unittest
class Masks(unittest.TestCase):
 def test_vertices(self):
  for m in range(6):
   for k in range(18-m):
    row=np.array([1]*k+[0]*(17-k-m)+[-1]*m)
    _,_,(a,b,il,iu,jl,ju)=limits(row)
    ys=[]
    for tail in product([0,1],repeat=m):
     z=np.r_[row[:17-m],np.array(tail,int)]
     ys.append((z==0)&(z.sum()-z>=8))
    assert min(sum(y) for y in ys)==jl and max(sum(y) for y in ys)==ju
    assert np.min(ys,axis=0).sum()==il and np.max(ys,axis=0).sum()==iu
 def test_prior(self):
  assert votes(0,16)[0]==F(9,17)
  for i in range(17):
   x=np.full(17,-1);x[i]=0
   m,p,_=limits(x);assert list(m[i])==[False,False,True,True] and p[i]==votes(0,16)
   x[i]=1;assert limits(x)[1][i]==p[i]
 def test_future(self):
  days=np.datetime64('2014-12-01')+np.arange(80)
  x=pd.DataFrame(dict(ticker=np.repeat(NAMES,80),date=np.tile(days,17),rv=np.tile(np.arange(80)+1.,17)))
  s=days[37];k=x.date>=pd.Timestamp(s)
  a=past(x,s)
  x.loc[k,'rv']=0
  b=past(x[~k],s);c=past(x,s)
  for ref in [b,c]:
   assert a[0]==ref[0] and a[0]<s
   np.testing.assert_array_equal(a[1],ref[1]);np.testing.assert_array_equal(a[2][0],ref[2][0])
   assert a[2][1:]==ref[2][1:]
  x.loc[k,'rv']=1
  drop=(x.ticker=='AFLT')&(x.date==pd.Timestamp(days[2]))
  z=x[~drop]
  mask=eligible(z,days,1);assert not mask[-1].any() and not mask[2,0] and mask[1,0] and mask[2,1]
  assert not mask[days.searchsorted(BAD)-1,NAMES.index('IRAO')]
  assert not eligible(x[~k],days[:37],22)[-22:].any()
 def test_full_design(self):synthetic()
if __name__=='__main__':unittest.main()
