from core790 import *
import unittest,itertools
class Testing(unittest.TestCase):
 def test_scaling(self):
  d=np.datetime64('2015-03-01');s=d+1;t=s+3
  a=response((10**20,4,0,22,10**11),d,s,t,1.,1.)
  b=response((10**22,3,0,1,2*10**11),t,t+3,t+4,1.,.5)
  z=person([a,b])
  assert z[0][1]<0<z[1][1] and z[4][0]==0
  assert z[1][2][t]==z[1][1]
  assert all(t[1]==0 for t in person([]))
 def test_exact(self):
  start=np.datetime64('2015-03-01');names=[]
  for i in range(3):
   rows=[]
   for j in range(11):
    d=start+j+i;s=d+1;t=d+3
    x=j*j+i;y=i*j
    rows.append((d,t,j%2,((x,y),(x,y),(x,y*3),(x,2*y),(x,y*3))))
   names.append(rows)
  for k in range(5):
   def brute(v):
    return sum((a[k][0]-b[k][0])*(a[k][1]-b[k][1]) for g in names for (d,t,c,a),(D,T,C,b) in itertools.combinations(g,2) if (v is None or v not in (d,t,D,T)) and (k!=4 or c==C))
   info,drop=panel([11]*3,[person(rows)[k] for rows in names])
   assert info['D']==brute(None)
   for day,val in drop.items():assert val==brute(day)
  assert person(names[0])[0][1]==0
 def test_prefix(self):
  ds=BAD+np.arange(-60,-20)
  t=np.repeat(ds,2)+np.tile(np.array([600,610],dtype='timedelta64[m]'),40)
  p=np.arange(80)+10.
  def data(t,p):
   d=np.unique(t.astype('datetime64[D]'));return measurements(d,t,p,np.ones(len(d)),'IRAO')[1]
  v=data(t,p)[27];s=ds[28];d=ds[27];a=measure(v,d,s,1.)
  assert a==measure(data(t[:56],p[:56])[27],d,s,1.)
  p[56:]+=1;assert a==measure(data(t,p)[27],d,s,1.)
  assert measure(v,d,s+1,1.)[-1][-1] and not a[-1][-1]
if __name__=='__main__':unittest.main()
