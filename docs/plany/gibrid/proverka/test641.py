from core641 import *
from test640 import Slots,Ordered,Marginals,Online
import unittest
class Guards(unittest.TestCase):
 def test_coverage(self):
  at=np.zeros((2,14));at[:,3:5]=1;at[:,0]=[25,50]
  w=np.array([.5,.5])
  a,e=affinity(at,w,np.array([1,3]),at,np.array([1,3]))
  np.testing.assert_array_equal(e,[1.,1.])
  np.testing.assert_array_equal(a,[.625,.625])
  at[:,5]=[0.,2.];at[:,10]=[3.,3.]
  z=at.copy();z[:,10]=5
  a,e=reliability(at,w,z,at[:,5:].mean(0))
  np.testing.assert_allclose(a,e)
  np.testing.assert_allclose(a,[2/3,2/3])
  at[:,10]=[1.,3.]
  a,e=reliability(at,w,at,at[:,5:].mean(0))
  np.testing.assert_allclose(a,[.6,.6])
  np.testing.assert_allclose(e,[.5,.5])
 def test_transfer(self):
  b=np.array([[.4,0.,-.1,-.3]])
  a=np.array([[.3,0.,.5,.2]])
  W=a>0
  np.testing.assert_array_equal(shift(a,W),[[.5,0.,.2,.3]])
  np.testing.assert_allclose(convert(b,W*.2),b*.2,atol=1.e-14)
  np.testing.assert_allclose(convert(b,a),a*(b-.01))
  assert not convert(b,np.zeros_like(b)).any()
  assert not convert(b,np.array([[0.,0.,.4,0.]])).any()
  assert coherence(np.array([1.]))==1 and coherence(np.array([-1.]))==0
  assert coherence(np.array([1.,-1.]))==0 and coherence(np.array([0.,0.]))==0
  assert coherence(np.array([2.,2.,0.]))==2/3
 def test_future(self):
  fixture=Slots();fixture.setUp()
  ax,d,values=fixture.ax,fixture.d,fixture.R
  frame=fixture.arr[22]
  X=features(d,d,values)[0]
  y=labels(ax,d[:90],22,X[:90],frame[:90])
  f=solve([y],d[90],{},[],[])
  base=predict(frame[90:],X[90:],f)[1]
  for ds,yy in ax:yy[90:]=np.nan
  with self.assertRaises(AssertionError):solve([y],d[80],{},[],[])
  for n in (91,128,180):
   z=values.copy();z[n-1:]=np.nan
   for days,v in [(d,z),(d[:n-1],values[:n-1].copy())]:
    old=features(d[:n],days,v)[0]
    fit=solve([labels(ax,d[:90],22,old[:90],frame[:90])],d[90],{},[],[])
    np.testing.assert_array_equal(predict(frame[90:n],old[90:],fit)[1],base[:n-90])
 def test_complete(self):
  import score641 as s
  s.ledger=[];s.groups=[];s.dec=[];s.splits=[]
  u=Slots();u.setUp()
  d=u.d
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,91,'2015Q2'),(91,180,'2015')]:
    days=d[lo:hi];path=u.arr[h][lo:hi]
    X=features(days,d,u.R)[0]
    X[0,:,2]=0;X[1,1:,2]=0
    par=[]
    beta=solve(mem,days[0],{},par,[])
    F=predict(path,X,beta,True)[1]
    ref=core640.predict(path,X,core640.solve(mem,days[0],{},[],[]))[1]
    for lab in 'HAD':
     np.testing.assert_array_equal(F[:,:,RULES.index(lab+'G')],ref[:,:,RULES.index(lab+'R')])
    assert (F[:2,:,5:]==path[:2,:,1:2]).all()
    if not mem:
     assert (F[:,:,5:]==path[:,:,1:2]).all() and all(row['weight']==0 for row in par)
     mem.append(labels(u.ax,days,h,X,path))
    else:
     assert all(row['imbalance']<1.e-10 for row in par)
     assert all(row['positive']==int(X[:,:,2].sum()) for row in par if row['rule'][1]=='G')
    key=dict(branch='synthetic',block=tag)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(u.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,u.ax,None,F,h)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
