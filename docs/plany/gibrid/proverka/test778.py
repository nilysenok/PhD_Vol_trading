from run778 import *
import unittest
def sample(n):
 s=np.datetime64('2015-01-01')+np.arange(n)
 a=[(s,np.ones(n)) for i in range(17)]
 r=np.zeros((n,17,6),'<i8')
 r[1:]=[1,U,U,0,0,U]
 v=np.zeros_like(r);v[1:,:,0]=16*U
 return s,a,r,v
class Test(unittest.TestCase):
 def test_half(self):
  r=sample(2)[2][1];r[:,5]=U+1;r[:,3:5]=[U//2,-U//2]
  assert vector(r)[0][:2]==[16,0]
  r[0,3:5]=[3*U//2,-3*U//2]
  assert vector(r)[0][2]==-32 and vector(r)[0][5]==32
  r[1]=0;assert not np.array(vector(r)).any()
 def test_windows(self):
  s,a,r,v=sample(85)
  aa,gg=positions(s,a,r,v,s)
  assert not gg[...,0].any()
  assert describe(aa[:22],gg[:22])[0]['active']==0
  assert aa[43,0]==23 and aa[43,21]==2
  r[5,0]=0
  a[1]=(np.delete(s,8),np.ones(84))
  o,p=pair(s[43],a,s,r)
  assert 5 not in p and 8 not in p and not set(o).intersection(p)
 def test_removed(self):
  s,a,r,v=sample(90);v[:]=0;v[44,:,0]=16*U
  t,g=positions(s,a,r,v,s[45:87])
  block,items=describe(t,g);z=items[0]
  assert z['pos']==z['neg']==21 and z['half']==42 and not z['stablepos']+z['stableneg']
  assert int(g[:,0,0,0].sum())==0 and z['absolute']==z['peak']==2
  v[45,:,0]=32*U;v[46,:,0]=-16*U
  g=agg([45,46],[42],v)
  assert g[0,0,0]-g[0,0,3]<0
 def test_prefix(self):
  s,a,r,v=sample(90);x=positions(s,a,r,v,s[[60]])
  v[60:]=0;r[60:]=0
  for y in (positions(s,a,r,v,s[[60]]),positions(s[:60],[(u[:60],t[:60]) for u,t in a],r[:60],v[:60],s[[60]])):
   for i,j in zip(x,y):np.testing.assert_equal(i,j)
if __name__=='__main__':unittest.main()
