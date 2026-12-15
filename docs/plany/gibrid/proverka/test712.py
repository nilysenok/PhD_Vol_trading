from core712 import *
from test711 import K714
import itertools,unittest
class K715(unittest.TestCase):
 def test_brier(self):
  rng=np.random.default_rng(42)
  for n in range(1,7):
   z=np.full(n,2);F=rng.random((n,3));F[0,1]=F[0,0]
   g,p,l=gaps(z,F)
   U=np.array(list(itertools.product([0,1],repeat=n)))
   y=((U[:,:,None]-F[None])**2).sum(1)
   for label,v in [('Q',y[:,0]),('P',y[:,1]),('R',y[:,2]),('QP',y[:,0]-y[:,1]),('QR',y[:,0]-y[:,2]),('RP',y[:,2]-y[:,1])]:
    np.testing.assert_allclose([sum(r) for r in g[label]],[v.min(),v.max()],rtol=0.,atol=2e-15)
 def test_empty(self):
  d,i=np.indices((33,17)).reshape(2,-1)
  for j in (0,1,2):
   z=np.full_like(i,j);a=fit(d,i,d,z,z)
   assert a[0]==0 and (a[-1]==.5).all()
  x=(d%2)*(i>0);z=(d%3==0).astype(int)
  active,q,c,k,F=fit(d,i,d,x,z)
  assert active and q==1/3 and c[0,1]==0 and F[0,1,2]==F[0,1,0]
  assert F[0,1,1]==(22*F[0,1,0])/22
  assert (F[:,2,1]==F[:,2,0]).all() and (F[:,2,2]==F[:,2,0]).all()
 def test_all(self):
  for end in (2016,2018):
   d=np.arange('2014-06-01',f'{end+1}-01-01',2,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD]);rng=np.random.default_rng(59)
   data=[]
   for i in range(17):
    t=d if i!=0 else np.delete(d,[155,158,160])
    y=rng.exponential(size=len(t));y[::37]=0
    if NAMES[i]=='IRAO':y[t==BAD]=np.nan
    data.append((t,y))
   seen=0;first=[]
   for b,h,ch,bank,F,sha,key,xs in blocks(data,end):
    seen+=1
    if b=='2015Q1':assert (F==.5).all()
    if b=='2015Q2':first.append(sha)
    a,i,u,x,z=key
    gaps(z,F[a,i]);assert not np.any((i==NAMES.index('IRAO'))&(u==BAD))
   assert seen==9*(1+4*(end-2015))
   alt=[]
   for i,(t,y) in enumerate(data):
    keep=t<np.datetime64('2015-07-01')
    if i==0:alt.append((t[keep],y[keep]))
    else:alt.append((t,np.where(keep,y,3*y)))
   replay=[]
   for b,h,ch,bank,F,sha,key,xs in blocks(alt,end):
    if b=='2015Q2':replay.append(sha)
    if b=='2015Q3':break
   assert first==replay
if __name__=='__main__':unittest.main()
