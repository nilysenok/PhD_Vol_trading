from core642 import *
from test618 import Ordered,Marginals,Online
from brier642 import calibrate
import unittest
class Clocks(unittest.TestCase):
 def setUp(self):
  self.days=d=np.datetime64('2014-11-01')+np.arange(240)
  rng=np.random.default_rng(645)
  self.ax=[(d,np.exp(rng.normal(size=len(d)))) for i in NAMES]
  self.R=rng.normal(size=(len(d),17,51))
  self.R[::40]=np.nan
  self.data=records(d,self.R,self.ax,d[-1]+1)
 def test_detect(self):
  r=np.full((3,17,51),np.nan)
  r[0,1:10,0:6]=1;r[0,1:10,1]=0;r[0,1:10,5]=-1
  r[1,1:10,0]=1;r[1,4:13,1]=1
  r[2,:,-1]=2
  y=pairs(r)[:,0]
  np.testing.assert_array_equal(y[0],[3,1,1,1,0,0,0])
  assert not y[1:].any()
 def test_loop(self):
  z=self.R[:3];z[1,1:,3]=np.nan
  out=pairs(z)
  for t,v in enumerate(z):
   for i in range(17):
    q=np.zeros(7)
    for k in range(0,50,2):
     ids=[j for j in range(17) if i!=j and np.isfinite(v[j,k:k+2]).all()]
     n=len(ids)
     if n<8:continue
     q[0]+=1
     for l in (0,1):
      a,b=sum(np.sign(v[j,k:k+2])*(-1)**(l*j) for j in ids)
      q[1+3*l]+=(a*a>=4*n and b*b<n)
      if min(a*a,b*b)>=2*n:q[2+3*l+int(a*b<0)]+=1
    np.testing.assert_array_equal(q,out[t,i])
 def test_states(self):
  n=np.ones((35,7),int);n[:,1:]=0;n[[0,5]]=0;n[[2,7],1]=1
  e,z=clocks(n)
  assert z[:9,0].tolist()==[23,24,0,1,2,23,24,0,1] and z[-1,0]==22
  assert e[0,0]==2
 def test_renew(self):
  t=np.broadcast_to([.6,.3,.1],(17,25,3))
  z=propagate(t,22)
  np.testing.assert_allclose(z,t,atol=1.e-13)
  assert abs(z[0,0,1]-.3*.6**22)>.1
  v=np.zeros_like(t);v[:,:,0]=1;v[:,0]=[0,1,0]
  assert propagate(v,5)[0,0,1]==1
 def test_gaps(self):
  d=self.days
  self.ax[0]=(np.delete(d,4),np.ones(len(d)-1))
  self.R[3,0]=np.nan
  a=records(d,self.R,self.ax,d[8])
  x,u=inputs(d[:8],a)
  assert np.isnat(u[0,0]) and (x[0,0,8:]==24).all()
  assert u[5,0]==d[3] and x[5,0,0]>0
  assert freq(a,0)[0].sum()==6 and freq(a,0,3)[0].sum()==4
 def test_cold(self):
  d=self.days;path=np.ones((30,17,5))
  fit=train(prefix(self.data,d[0]),[],5,d[0])
  f,z=predict(path,inputs(d[:30],self.data)[0],fit)
  assert np.all(f==1)
  np.testing.assert_allclose(z['FR'],1/3)
 def test_markov(self):
  q=freq(self.data,0);pi=(q.sum(1)+1)/(q.sum((1,2))[:,None]+3)
  t=smooth(q,pi)
  for k in range(25):
   target=np.mean(q[1:,k],axis=0)
   prior=(target+22*pi[0])/(target.sum()+22)
   np.testing.assert_allclose((q[0,k]+22*prior)/(q[0,k].sum()+22),t[0,k])
   np.testing.assert_allclose(propagate(t,1)[0,k],t[0,k]@t[0,[min(22,k+1) if k<23 else 24,0,23]])
 def test_future(self):
  d=self.days
  a=inputs(d,self.data)
  for n in (1,80,220):
   R=self.R.copy();R[n-1:]=np.nan
   b=inputs(d[:n],records(d,R,self.ax,d[-1]+1))
   c=inputs(d[:n],records(d,self.R,self.ax,d[n-1]))
   for x,y,z in zip(a,b,c):
    np.testing.assert_array_equal(y,x[:n]);np.testing.assert_array_equal(z,y)
 def test_unknown(self):
  d=self.days[:2]
  f=train(prefix(self.data,d[0]),[],1,d[0])
  _,p=predict(np.ones((2,17,5)),inputs(d,self.data)[0],f)
  for z in p.values():z[:,:,1]=.9
  r=calibrate({},d,np.ones((2,17)),1,records(self.days,np.full_like(self.R,np.nan),self.ax,d[-1]+2),p,f)
  assert r[0]['wrong']==r[0]['raised']==34 and r[0]['actual']==0.
 def test_all(self):
  import score642 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.days
  for h in H:
   mem=[]
   for start,stop,blk in [(10,100,'2015Q1'),(100,200,'2016')]:
    days=d[start:stop]
    fit=train(prefix(self.data,days[0]),mem,h,days[0])
    path=np.ones((len(days),17,5))
    F,z=predict(path,inputs(days,self.data)[0],fit)
    if mem:
     for code in 'FPR':
      for k in 'LEGUC':assert abs(F[:,:,RULES.index(code+'R')]-F[:,:,RULES.index(code+k)]).max()>1.e-10
    else:
     mem.append(sample(self.ax,days,h,self.data,path[:,:,1]))
     with self.assertRaises(AssertionError):train(self.data,mem,h,days[-1])
    key=dict(branch='synthetic',block=blk)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,self.ax,None,F,h)
    assert len(calibrate(key,days,y,h,self.data,z,fit))==18
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
