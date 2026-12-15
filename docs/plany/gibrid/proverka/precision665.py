"""Numerical audit of only the 2015Q2 h22 support rows. No forecasts."""
from run665 import *
from decimal import Decimal as Z,getcontext
def traj(p):
 w=[0,1];a=[0,1];b=[0,1]
 hit=[0];free=[0];occ=[1]
 for k in range(44):
  hit.append(w[0]*p[0][1]+w[1]*(p[2][1]+p[2][3]))
  w=[w[0]*p[0][0]+w[1]*p[2][0],w[1]*p[2][2]]
  free.append(a[0]*(p[0][1]+p[0][3])+a[1]*(p[2][1]+p[2][3]))
  a=[a[0]*p[0][j]+a[1]*p[2][j] for j in (0,2)]
  b=[b[0]*p[1][1]+b[1]*p[3][1],b[1]*p[3][3]]
  occ.append(sum(b) if k<43 else 0)
 return hit,free,occ
def K(o):
 return [sum((o[j]-o[j+1])/(j+1) for j in range(l,44)) for l in range(44)]
def calc(x,p,s,q):
 hit,a,o=traj(p)
 h0,_,o0=traj(q)
 lo=Z(0);hi=Z(1)
 for _ in range(64):
  r=(lo+hi)/2
  if sum(r**j for j in range(44))<sum(o):lo=r
  else:hi=r
 v=[Z(int(i==x)) for i in range(4)]
 u=[];c=[]
 for _ in range(23):
  u.append(v[0]*p[0][2]+v[1]*p[1][2])
  c.append(v[0]*p[0][3]+v[1]*p[1][3])
  v=[sum(row[j]*b for row,b in zip(p,v)) for j in range(4)]
 conv=lambda x,k:sum(a*b for a,b in zip(reversed(x),k))
 rho=sum(hit);e=u[-1]+c[-1]
 pi=(s[0][3]+s[1][3])/sum(s[0][2:]+s[1][2:])
 return np.array([conv(u,hit),conv(u,h0)*rho/sum(h0),conv(u,a)*rho/sum(a),u[-2]*rho,sum(u[:-1])*rho/44,u[-1],
 conv(c,K(o)),conv(c,K(o0)),conv(c,o)/sum(o),conv(c,o),conv(c,K([((lo+hi)/2)**j for j in range(44)]+[Z(0)])),c[-1],
 c[-1],e*pi,v[3],c[0],c[-2],e],dtype=object)
def norm(x):return sum(x*x).sqrt()
def computed(raw,days,nd):
 getcontext().prec=nd
 d,x=states(raw,days[-1]);u=d.searchsorted(days)-1;g=x[u];n,p0,m,s=est(x[:u[0]+1]);level={22:np.stack([values(p,r,kernels(p,p0),22) for p,r in zip(m,s)])}
 axes=axis(raw)
 Q=[[Z(int(y)+1)/int(sum(row)+4) for y in row] for row in n.sum(0)]
 out=[]
 for i,(ds,ys) in enumerate(axes):
  ids=np.where((ds>=days[0])&(ds<=days[-1]))[0]
  initial=days.searchsorted(ds[ids[:-22]][ys[ids[22:]]>=0])
  observed=g[initial,i];observed=observed[observed>=0]
  S=[[Z(int(y))+22*u for y,u in zip(row,q)] for row,q in zip(n[i],Q)]
  P=[[z/sum(r) for z in r] for r in S]
  vals={x:calc(x,P,S,Q) for x in set(observed)}
  v=np.stack([vals[x] for x in observed])
  np.testing.assert_allclose(v.astype(float),level[22][i,observed,:18],atol=2.e-15,rtol=0)
  out.append(v-v.sum(0)/len(v))
 xx=np.concatenate(out).T
 return [(sig,mode,norm(x),norm(y),abs(sum(x*y))/(norm(x)*norm(y))) for s,sig in enumerate('SVA') for x in [xx[s*6]] for mode,y in zip('LEGUC',xx[6*s+1:6*s+6])]
def run():
 raw=read(2016)
 raw=raw[raw.date<pd.Timestamp('2015-04-01')]
 days=np.unique(raw[raw.date.dt.year==2015].date.to_numpy('datetime64[D]'))
 a=computed(raw,days,65);b=computed(raw,days,100)
 for v,w in zip(a,b):assert abs(v[-1]-w[-1])<Z('1e-49')
 for tag,file in [('independent',D/'support665.csv'),('author',P/'early_665/support.csv')]:
  data=pd.read_csv(file,float_precision='round_trip')
  print(tag)
  for s,m,x,y,r in b:
   v=data[(data.h==22)&(data.block=='2015Q2')&(data.signal==s)]['cosine'+m].values
   assert v[0]==v[1]
   print(s,m,'norm',float(x),float(y),'cos',float(r),'delta',v[0]-float(r))
 print('PASS')
if __name__=='__main__':run()
