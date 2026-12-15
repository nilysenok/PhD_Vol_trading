from core707 import *
import unittest,pandas as pd
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-12)
class Tests(unittest.TestCase):
 def test_bound(self):
  x=np.arange('2014-01-01','2014-05-01',dtype='datetime64[D]');P=np.ones((len(x),51),bool);r=np.ones(len(x))
  z=statuses(x,P,r,x)
  assert np.where(z[:,0,1])[0][0]==44 and np.where(z[:,1,1])[0][0]==66
  assert np.where(z[:,0,3])[0][0]==66 and np.where(z[:,1,3])[0][0]==88
  P[22,4]=False
  assert not statuses(x,P,r,x)[88,1,3] and statuses(x,P,r,x)[89,1,3]
  r[:22]=0
  assert not statuses(x,P,r,x)[88,1,2]
  r[0]=1;r[1]=np.nan
  assert not statuses(x,P,r,x)[88,1,2]
 def test_times(self):
  ds=np.array([BAD-1,BAD,BAD+1])
  t=(ds[:,None]+np.arange(600,1101,10)*np.timedelta64(1,'m')).flatten()
  c=np.ones(len(t));o=c.copy();o[2]=0;c[-2]=np.nan
  g=maskgrid(ds,t[:-1],o[:-1],c[:-1])
  eq(g.sum(1),[50,0,49])
 def test_shape(self):
  rng=np.random.default_rng(42);v=rng.uniform(size=(44,51));u=rng.uniform(size=51)
  z=day(v,u,1.)
  eq(z,day(v,u*10,10.))
  w=1/(51*distribution(v[22:]))
  full=[fsum(u*np.roll(w,j)) for j in range(51)]
  inter=[fsum(u*np.r_[w[0],np.roll(w[1:-1],j),w[-1]]) for j in range(49)]
  eq(np.exp(z[0]),(1+full[0])/(1+np.mean(full)))
  eq(np.exp(z[1]),(1+full[17])/(1+np.mean(full)))
  eq(np.exp(z[4]),(1+inter[0])/(1+np.mean(inter)))
  eq(np.exp(z[5]),(1+inter[17])/(1+np.mean(inter)))
  eq(z[6],max(.5*abs(distribution(v[22:])-distribution(v[22:][np.arange(22)!=k])).sum() for k in range(22)))
  assert z[6]>0 and len(set(z))==len(z)
  u[1:-1]=0;eq(day(v,u,1.)[4:6],0)
  eq(day(v,np.zeros(51),1.)[:6],0)
  b=rng.uniform(.5,2.,90);energy=rng.uniform(size=(90,51))
  a=measure(energy,b,88);eq(a,measure(energy*7,b*7,88));eq(a,measure(energy[:88],b[:88],88))
  assert a[8]!=a[-1]
 def test_influence(self):
  x=np.zeros((44,51));u=np.ones(51)
  eq(day(x,u,1.),0)
  x[-1,:]=1.
  eq(day(x,u,1.)[6:8],[0.,1.])
  x[-1,:]=0;x[-1,0]=1
  eq(day(x,u,1.)[6:8],[25/51,1.])
 def test_branches(self):
  rs=[]
  for br,y in [('full',2016),('T2019',2018)]:
   base=np.arange('2014-01-01',f'{y+1}-01-01',dtype='datetime64[D]')
   dates=base[base>=np.datetime64('2015-01-01')]
   personal=[];mask=[]
   for i in range(17):
    d=np.delete(base,463) if i==3 else base
    p=np.ones((len(d),51),bool);p[d==BAD]=False
    rv=np.ones(len(d))
    if i==3:rv[d==BAD]=np.nan
    personal.append(d);mask.append(statuses(d,p,rv,dates))
    for j in [0,95,-1]:
     ok=d<dates[j]
     eq(mask[-1][j],statuses(d[ok],p[ok],rv[ok],dates[[j]])[0])
     eq(mask[-1][j],statuses(d,p&ok[:,None],rv*ok,dates[[j]])[0])
   full=np.stack(mask,axis=1)
   for b in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
    cut=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')+1
    r=blocks(dict(branch=br,block=str(b)),dates,personal,full,cut,end)
    r2=blocks(dict(branch=br,block=str(b)),dates[dates<end],[x[x<cut] for x in personal],full[dates<end],cut,end)
    assert r==r2
    rs.extend(r)
  assert len(rs)==1836 and len(gate(rs))==12
if __name__=='__main__':unittest.main()
