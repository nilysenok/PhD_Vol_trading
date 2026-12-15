from core592 import NAMES,H,BAD,base,np
from math import gamma,log
powers=np.arange(1,9)/8
fields='d0 d1 d2 d3 A B H'.split()
def calc(m):
 l=np.log(m)
 d0=l[...,7]
 d1,d2,d3=[(l[...,6-j]-l[...,j])/(1-2*p) for j,p in enumerate(powers[:3])]
 return np.stack((d0,d1,d2,d3,d1-d3,d2-d0,m[...,3]/np.sqrt(m[...,7])),axis=-1)
def laws():
 p=powers;q=p*(1-p)
 e=7/9
 out={'E':np.array([gamma(1+t) for t in p]),'L':np.exp(-q*e/2),'M':1/(1+q/3)}
 r=1/22
 for tag,delta in zip('PN',[log(2),-log(2)]):
  variance=e-r*(1-r)*delta**2
  scales=np.array([1.,np.exp(delta)])
  weights=np.array([1-r,r])
  u=scales/(scales*weights).sum()
  out[tag]=(u[:,None]**p*weights[:,None]).sum(0)*np.exp(-q*variance/2)
 return out
def theta():
 out=[]
 for law,m in laws().items():
  z=calc(m)
  if law in 'LM':
   assert np.max(abs(z[4:6]))<1e-12
   z[4:6]=0
  out.append(dict(law=law,**dict(zip(fields,z))))
 return out
def observations(ds,y,now,xp,h,name):
 d=(ds>=now[0])&(ds<=now[-1])
 t=ds[d]
 assert np.isin(t,now).all()
 u=t[:-h];v=t[h:];idx=now.searchsorted(u)
 val=y[d][h:]
 assert (val>=0).all() and np.isfinite(val).all() and (u<v).all()
 assert len(xp)==len(now) and (xp>0).all() and np.isfinite(xp).all()
 regime=np.array([base(np.where((name=='IRAO')&(ds[:j]==BAD),np.nan,y[:j]))[1] for j in np.flatnonzero(d)[:-h]]) if len(v) else np.array([],int)
 return u,v,val/xp[idx],regime
def single(r):
 assert (r>0).all() and len(r)
 return calc((r[:,None]**powers).mean(0))
def estimates(data):
 grid=np.unique(np.concatenate([v[r>0] for _,v,r,_ in data]))
 z=[];pool=[];bounds=[]
 for u,v,r,t in data:
  w=v[r>0];x=r[r>0]
  assert len(x)>=2 and len(np.unique(w))==len(x)
  a=x[:,None]**powers
  f=a.sum(0)
  curr=calc(f/len(x))
  deleted=calc((f-a)/(len(x)-1))[:,4:]
  for j in (0,-1):np.testing.assert_allclose(deleted[j],single(np.delete(x,j))[4:],rtol=0,atol=1.e-10)
  z.append(curr);bounds.append([deleted.min(0),deleted.max(0)])
  daily=np.tile(curr[4:],(len(grid),1))
  daily[grid.searchsorted(w)]=deleted
  pool.append(daily)
 overall=np.mean(pool,axis=0)
 return np.vstack([z,np.mean(z,axis=0)]),np.array(bounds+[[overall.min(0),overall.max(0)]]),grid,overall
def evidence(rows,theory):
 result=[]
 for h in H:
  for law in theory:
   for field in 'ABH':
    for direction in ([1] if field=='H' else [-1,1]):
     rec=dict(h=h,law=law['law'],field=field,direction=direction)
     for br in ['full','T2019']:
      selected=rows[(rows.branch==br)&(rows.h==h)];inside=outer=0
      def ok(x):return direction*(x-law[field])>1.e-10
      for b,a in selected.groupby('block'):
       p=a[a.ticker=='ALL'].iloc[0]
       valid=ok(p[field]) and ok(p[field+('min' if direction==1 else 'max')]) and ok(a[a.ticker!='ALL'][field]).sum()>=9
       if 'Q' in b:inside+=int(valid)
       else:outer=int(valid)
      rec[br+'_inner']=inside;rec[br+'_outer']=outer
     rec['passed']=int(rec['full_inner']>=3 and rec['T2019_inner']>=9 and rec['full_outer'] and rec['T2019_outer'])
     result.append(rec)
 return result
