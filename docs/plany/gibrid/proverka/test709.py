from pre709 import *
from test708 import Tests,unittest
from test639 import Slots
class K712(unittest.TestCase):
 def test_both(self):
  rng=np.random.default_rng(42)
  for end in (2016,2018):
   d=np.arange('2014-12-01',f'{end+1}-01-01',3,dtype='datetime64[D]')
   dates=d[d>=np.datetime64('2015-01-01')]
   cal=[np.delete(d,54) if i==3 else d for i in range(17)]
   rv=[(s,rng.random(len(s))) for s in cal]
   for s,r in rv:r[::19]=0
   z=rng.uniform(-1,1,size=(len(dates),17,8));on=rng.random(z.shape[:2])>.01
   xp=rng.uniform(.25,1.25,z.shape[:2])
   X=design(on,z)
   for b in periods(end):
    cut=np.datetime64(b.start_time,'D')
    stop=np.datetime64(b.end_time,'D')
    idx=(dates>=cut)&(dates<=stop)
    v=targets0(dates,cal,cut)
    short=[(s[s<cut],y[s<cut]) for s,y in rv]
    for m,h in enumerate(H):
     sel=valid(X[idx],dates,short,cut,X,v[:,:,m],h,xp)
     s,u,a,r=sel[0]
     assert len(s)==0 or u.max()<cut
     params=[];cells=[]
     bank=solve(sel,cut,{},params,cells)
     path=np.ones((idx.sum(),17,5));path[:,:,1]=xp[idx]
     F=predict(path,X[idx],bank,True)[1]
     assert np.array_equal(F[:,:,RULES.index('AE')],F[:,:,RULES.index('SC')])
     if not len(s):np.testing.assert_equal(F[:,:,5:],np.repeat(path[:,:,[1]],18,axis=-1))
 def test_exact(self):
  n=45
  z=np.random.default_rng(2).normal(size=(n,17,8));d=np.arange('2015-01-01','2015-02-15',dtype='datetime64[D]')
  z[:,:,2]=z[:,:,0]/2
  X=design(np.ones((n,17)),z)
  mem=[(d,d+1,X[:,0],np.zeros(n))]
  fit=solve(mem,d[-1]+2,{},[],[])
  assert not fit[0]['AR'][0]['identified']
  z[:,:,6]=1
  X=design(np.ones((n,17)),z)
  fit=solve([(d,d+1,X[:,0],np.zeros(n))],d[-1]+2,{},[],[])
  assert not fit[0]['SR'][0]['identified']
if __name__=='__main__':unittest.main()
