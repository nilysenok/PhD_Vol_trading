from core736 import *
import unittest
class T(unittest.TestCase):
 def test_affine(self):
  p=[(i,i*i%11) for i in range(17)]
  p[7]=p[8]
  g=[F(1+3*x-y,7) for x,y in p]
  shifted=0
  for i in range(17):
   a=address(p,i);b=address(p[-1:]+p[:-1],i)
   assert dot(a,g)==g[i]
   shifted+=int(dot(b,g)!=g[i])
  assert shifted>0
  bank=menu(p,7)
  assert len([z for z in bank if z[0][8]==1])==1
  assert len(bank)>1 and gap(far(bank),g)==(0,0) and envelope(bank,g) is None
  new=g.copy();new[8]+=1
  u=envelope(bank,new)
  assert u[-1]>0 and gap(u,new)[0]>0
  assert gap(u,g)[0]==0
 def test_exclusion(self):
  s=np.arange('2015-03-01','2015-04-04',dtype='datetime64[D]')
  ax=[(s,np.arange(len(s)).astype(float)) for _ in NAMES]
  ax[0]=(np.delete(s,8),np.delete(ax[0][1],8))
  obs=samples(ax,s,np.ones((len(s),17)),list(range(len(s))),1)
  n,d,c,g=fit(obs)
  assert n==len(s)-2 and c==1 and d==s[-1] and g[1]==1
  assert fit(obs,0)[0]==len(s)-1
  assert fit(obs[:12])[-1] is None
  assert fit([])==(0,None,0,None)
  assert fit([(u,1,r,v) for u,z,r,v in obs])[-1] is None
  assert fit([(u,z,[999]+r[1:],v) for u,z,r,v in obs],0)==fit(obs,0)
 def test_timing(self):
  d=np.arange('2014-10-01','2015-04-01',dtype='datetime64[D]');s=d[-90:]
  a=[]
  for j,name in enumerate(NAMES):
   y=1.5+np.sin(j+np.arange(len(d)))
   if name=='IRAO':y[d==BAD]=np.nan
   a.append((d,y))
  z=signals(a,s)
  assert np.sum([t is None for t in z])==24
  assert z[np.flatnonzero(s==BAD)[0]] is not None
  for j in (0,-1,50):
   for axes in [[(d[d<s[j]],y[d<s[j]]) for d,y in a],[(d,np.where(d>=s[j],999.,y)) for d,y in a]]:
    assert signals(axes,s[[j]])==[z[j]]
if __name__=='__main__':unittest.main()
