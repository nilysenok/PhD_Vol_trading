from core726 import *
import unittest
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1.e-11)
class Mellin(unittest.TestCase):
 def test_theory(self):
  p=powers
  t={row['law']:row for row in theta()}
  close(t['E']['H'],np.sqrt(np.pi)/2)
  close(t['L']['H'],np.exp(-7/72))
  close(t['M']['H'],12/13)
  for tag in 'LM':assert t[tag]['A']==t[tag]['B']==0.
  for law,m in laws().items():
   scales=np.exp(-np.array([.01,2.,4.])[:,None]*p*(1-p)/2)
   combined=calc(m*scales.mean(0)*7**p)
   close(combined[:4],calc(m)[:4]+log(7))
   close(combined[4:6],calc(m)[4:6])
   assert combined[-1]<calc(m)[-1]
 def test_scale(self):
  close(single(np.full(4,3.)),[log(3)]*4+[0,0,1])
  x=np.array([.2,.7,1.,1.e-6,304.])
  close(single(x*6.),single(x)+np.array([log(6)]*4+[0]*3))
 def test_delete(self):
  data=[]
  for i in range(17):
   v=np.array([4,5,7+i]);x=np.array([8.,.25+i,2.])
   if i==1:x[1]=0.
   data.append((None,v,x,None))
  z,b,grid,daily=estimates(data)
  for row,t in zip(daily,grid):
   close(row,np.mean([single(x[(v!=t)&(x>0)])[4:] for _,v,x,_ in data],axis=0))
  close(b[1],[[0.,0.,1.]]*2)
 def test_early(self):
  d=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]');q=np.arange('2015-01-01','2015-02-01',dtype='datetime64[D]')
  y=np.linspace(.05,1.,len(d));y[d==q[3]]=0
  for h in H:
   data=observations(d,y,q,np.ones(len(q)),h,'IRAO')
   assert len(data[0])==len(q)-h and data[0][-1]==q[-h-1]
   if h==1:assert BAD in data[1] and np.count_nonzero(data[2]==0)==1
   ok=d<=q[-1]
   for out in (observations(d[ok],y[ok],q,np.ones(len(q)),h,'IRAO'),observations(d,np.where(ok,y,1000.),q,np.ones(len(q)),h,'IRAO')):
    for a,b in zip(out,data):np.testing.assert_equal(a,b)
if __name__=='__main__':unittest.main()
