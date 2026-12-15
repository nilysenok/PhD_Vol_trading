from core746 import *
import unittest
class Test(unittest.TestCase):
 def test_labels(self):
  s=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
  raw=pd.concat([pd.DataFrame(dict(ticker=t,date=s,rv=1.)) for t in NAMES])
  for h in H:
   y,v,m=label(raw,s,h)
   self.assertEqual((y>0).sum(),17*(len(s)-h))
   self.assertEqual(m.sum(),(y>0).sum()-int(h<20))
   self.assertTrue((s[np.where(m)[0]]<v[m]).all())
 def test_roots(self):
  u=np.ones(30)
  self.assertEqual(tmin(u,0,1,0,u*9),-.25)
  self.assertEqual(tmin(u,0,1,0,u*.05),.25)
  for k in [-.1,0.,.1]:
   self.assertAlmostEqual(tmin(u*0,0,1,k,u),k)
   self.assertAlmostEqual(tmin(u,0,1,0,u*(1/(1+k)-22*k/30)),k)
 def test_unequal(self):
  b=np.array([.25,-.1,-.15]);r=np.array([2.,1.,.55]);w=np.array([.5,.25,.25])
  d=b[::-1];p=effect(b,r,w,np.array([1,1,2]),d)
  q=lambda y:y-1-np.log(y)
  self.assertAlmostEqual(p['gain'],np.sum(w*(q(r)-q((1+b)*r))))
  self.assertAlmostEqual(p['route']+p['logpart'],np.sum(w*(q((1+d)*r)-q((1+b)*r))))
  self.assertGreater(abs(p['logpart']),.001)
 def test_calendar(self):
  s=np.arange(16666,16670)
  cal=[np.arange(16000,16700) for _ in NAMES];cut=s[0]-3
  result=law(cal,s,cut)[0]
  for ix in [0,-1]:
   for repl in [[],[16999]]:
    sub=[np.r_[a[a<s[ix]],repl].astype(int) for a in cal]
    alt=law(sub,s[[ix]],cut)[0]
    for h in H:np.testing.assert_equal(result[h][[ix]],alt[h])
  t,i=np.indices((31,17)).reshape(2,-1)
  for h in H:
   e=exposure(result[h][:,:,:,4])
   for j in range(3):
    now=e[:,:,j]
    np.testing.assert_equal(issue(now,fit([],cut)),0.)
    old=(t,i,t+h,now[t%4,i],np.arange(len(t))*.02+1)
    model=fit([old],cut)
    out=issue(now,model)
    np.testing.assert_allclose(np.roll(out[:,:,2]-out[:,:,0],1,axis=1),out[:,:,3]-out[:,:,0],atol=1.e-15)
    for after in [1.,9.]:
     records=[old,(t,i,t+cut,old[3],old[-1]*after)]
     np.testing.assert_equal(out,issue(now,fit([r for r in records if r[2].max()<cut],cut)))
if __name__=='__main__':unittest.main()
