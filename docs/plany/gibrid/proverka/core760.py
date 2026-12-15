from core759 import rawdata,panel,P10,F,np,H,NAMES,label
from core758 import step,DQ,fsum
def dec(x):return DQ.from_float(float(x))
signals='NSV'
rules='B XP T P OR A L'.split()+[s+k for s in signals for k in ('G0','I0','S0')]
def compress(t):
 z=[F(x,P10+x) for x in t]
 m=sum(z[:3])/3
 x=[v-m for v in z[:3]]
 assert sum(x)==0
 return list(map(float,[z[4],z[3],m,*x]))
def contrasts(u):
 return np.array([compress(t) for t in u[:,:,4:].reshape(-1,5).tolist()]).reshape((*u.shape[:2],6))
def learn(rows,cut):
 w=[];r=[];idx=[[] for _ in NAMES]
 x=[[] for _ in range(6)]
 for l,(v,i,n,ratio,features) in enumerate(rows):
  assert v<cut
  idx[i].append(l);r.append(ratio);w.append(n)
  for col,z in zip(x,features):col.append(z)
 zero=[DQ(0)]*len(w)
 h,e=[step(t,zero,r,w,DQ(0)) for t in x[:2]]
 a=[(h*u+e*v)/2 for u,v in zip(x[0],x[1])]
 m=step(x[2],a,r,w,DQ(0))
 b=[u+m*v for u,v in zip(a,x[2])]
 pars=[]
 for col in x[3:]:
  t=step(col,b,r,w,DQ(0))
  person=[t]
  for ii in idx:
   u=[col[j] for j in ii]
   person.append(step(u,[b[j] for j in ii],[r[j] for j in ii],[1]*len(ii),t) if any(u) else t)
  pars.append(person)
 return (h,e,m),pars
def act(p,i,row):
 (h,e,m),params=p
 z=tuple(map(dec,row))
 a=(h*z[0]+e*z[1])/2
 b=a+m*z[2]
 u=[a,b]+[b+k[j]*x for x,k in zip(z[3:],params) for j in [0,i+1,(i-1)%17+1]]
 assert max(map(abs,u))<=DQ('.375')
 return list(map(float,u))
def parts(r,n,bi,bs):
 if bi==bs:return DQ(0),DQ(0)
 return r*(bs-bi)/n,((1+bi)/(1+bs)).ln()/n
