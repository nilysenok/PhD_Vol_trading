from core717 import *
from test716 import End,K714
import unittest
class K720(unittest.TestCase):
 def test_bound(self):
  F=np.array([[[.4,.1,.3,.2],[.1,.2,.6,.1],[.3,.3,.1,.3]]])
  z=loss(np.repeat(F,15,0),np.arange(1,16))
  assert ((z['sym_lo']+z['dir_lo'])<z['qp_lo']-1.e-12).any()
  for j in range(1,16):
   v=[sum((F[0,0]-p)**2)-sum((F[0,1]-p)**2) for i,p in enumerate(np.eye(4)) if j&(1<<i)]
   np.testing.assert_allclose([min(v),max(v)],[z['qp_lo'][j-1],z['qp_hi'][j-1]],atol=1e-14,rtol=0.)
  rev=loss(np.repeat(F[:,:,[0,2,1,3]],15,0),np.array([(j&9)|((j&2)<<1)|((j&4)>>1) for j in range(1,16)]))
  for k in z:np.testing.assert_allclose(z[k],rev[k],atol=1e-14,rtol=0.)
 def test_groups(self):
  a,i=np.indices((33,17)).reshape(2,-1)
  for ch in CH:
   J=np.array(([1,8] if ch=='A' else [2,4]))[a%2]
   x=((a%3==0)&(i!=0)).astype(int)
   active,f=fit(ch,(a,i,a,x,J))
   assert active and (f[:,2,0]==f[:,2,1]).all() and (f[0,1,0]==f[0,1,1]).all()
   if ch=='A':
    for k in (1,8,9):assert not loss(f[:,0],np.full(17,k))['dir_lo'].any()
   active,f=fit(ch,tuple(z[:0] for z in (a,i,a,x,J)))
   assert not active and f[0,0,0,0]==(.5 if ch=='A' else .25)
 def test_both(self):
  for y in (2016,2018):
   d=np.arange('2014-06-01',f'{y+1}-01-01',3,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD]);rng=np.random.default_rng(59)
   data=[]
   for i,name in enumerate(NAMES):
    t=d if i!=0 else np.delete(d,[95,96])
    v=rng.exponential(size=len(t));v[::17]=0
    if name=='IRAO':v[t==BAD]=np.nan
    data.append((t,v))
   seen=0;first=[]
   for b,h,ch,active,F,sha,key in blocks(data,y):
    seen+=1
    if b=='2015Q1':assert not active
    if b=='2015Q2':first.append(sha)
    a,i,u,x,J=key
    loss(F[a,i],J)
   assert seen==9*(1+4*(y-2015))
   alt=[]
   for i,(t,v) in enumerate(data):
    keep=t<np.datetime64('2015-07-01')
    if i==0:alt.append((t[keep],v[keep]))
    else:alt.append((t,np.where(keep,v,3*v)))
   r=[]
   for b,h,ch,active,F,sha,key in blocks(alt,y):
    if b=='2015Q2':r.append(sha)
    if b=='2015Q3':break
   assert first==r
if __name__=='__main__':unittest.main()
