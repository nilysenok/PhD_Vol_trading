from core774 import *
from math import lcm
from decimal import Decimal as T, getcontext
from fractions import Fraction
getcontext().prec=60
L=lcm(*range(1,18))
U=unit
rules='B XP T P OR M IM'.split()+[k+'_'+r for k in 'ABCI' for r in ['D','F','Q','P','N0']]
def ready(parts,cut):
 if not parts:return dict(days=0,n=0,names=0,last='',ready=0,dates=0,active=0)
 s,i,v,g,b=(np.concatenate(x) for x in zip(*parts))
 assert (s<v).all() and (v<cut).all()
 ok=len(np.unique(s[g]))>=22 and len(np.unique(i[g]))==17
 for j in range(3):
  for z in [1,-1]:
   u=g&(z*b[:,j]>0)
   ok=ok and len(np.unique(s[u]))>=2 and len(np.unique(i[u]))>=(17 if j==1 else 9)
 return dict(days=len(np.unique(s)),n=len(s),names=len(np.unique(i)),last=str(max(v)),ready=int(g.sum()),dates=len(np.unique(s[g])),active=int(ok))
def rn(y,x):return round(Fraction(float(y))*U/Fraction(float(x)))
def norm(z):return T(z)/(U//4+abs(z))
def rotate(items):
 # Each input is (R times L/n_s in integer grid, q).
 lengths=[a*sum(q[2:6]) for a,q in items]
 total=sum(lengths);start=0;spans=[]
 for i,l in enumerate(lengths):
  if l:spans.append((2*start,2*(start+l),i))
  start+=l
 if not spans:return [[T(a*t) for t in q] for a,q in items],0,0
 shifts=[(a+c,b+c,j) for c in [-total,total] for a,b,j in spans]
 j=0;shared=0
 out=[[T(a*t) for t in q] for a,q in items]
 for left,right,i in spans:
  while shifts[j][1]<=left:j+=1
  now=left;amt=[T(0)]*4
  while now<right:
   a,b,k=shifts[j]
   assert a<=now<b
   length=min(right,b)-now
   if i==k:shared+=length
   row=items[k][1][2:6]
   for l,x in enumerate(row):amt[l]+=T(length*x)/(2*sum(row))
   now+=length
   if now==b:j+=1
  assert abs(sum(amt)-lengths[i])<T('1e-18')
  out[i][2:6]=amt
 old=[sum(a*q[j] for a,q in items) for j in range(7)]
 assert max(abs(sum(u)-v) for u,v in zip(zip(*out),old))<T('1e-18')
 return out,total,shared
def batch(s,m,v,y,xp,z,hs):
 keep=m&(z[:,:,0]==1)
 n=keep.sum(1)
 out=[]
 for i,(ds,f) in enumerate(hs):
  rows=[];items=[]
  for j in np.flatnonzero(keep[:,i]):
   d=ds.searchsorted(v[j,i]);assert ds[d]==v[j,i]
   q=f[d,43:50].tolist();assert sum(q)==U
   w=L//int(n[j]);r=rn(y[j,i],xp[j,i]);assert r>0
   items.append((r*w,q))
   rows.append((i,T(w)/L,T(r)/U,list(map(norm,z[j,i,52:55].tolist())),[T(t)/U for t in q]))
  p,total,overlap=rotate(items)
  for row,r in zip(rows,p):out.append(row+([t/(L*U*U) for t in r],))
  yield out[-len(rows):] if rows else [],total,overlap
def fit(rows,idx,mass,shared,active=True):
 N=sum(r[1] for r in rows)
 ans=dict(n=len(rows),weight=float(N),mu=1.,center=0.,t=0.,V=0.,a=0.,Vp=0.,Vn=0.,mass=0.,selfmass=0.)
 if not active:return ans,None
 center=sum(w*zs[idx] for _,w,r,zs,q,p in rows)/N
 S=sum(w*r for _,w,r,zs,q,p in rows)
 mu=(S+22)/(N+22)
 C=[T(0)]*7;B=C.copy();P=C.copy();D=T(0);x=[]
 for _,w,r,zs,q,p in rows:
  d=zs[idx]-center;assert abs(d)<2
  x.append(d);D+=w*r*d
  for k in range(7):
   y=w*r*q[k]
   C[k]+=y;B[k]+=d*y;P[k]+=d*p[k]
 pi=[(u+T(22)/7)/(S+22) for u in C]
 t=D/(8*(S+22))
 def variance(sums):
  slope=[v/(8*(u+T(22)/7)) for v,u in zip(sums,C)]
  assert abs(sum(a*b for a,b in zip(slope,pi))-t)<T('1e-46') and max(map(abs,slope))<=T('0.25')
  var=sum(a*(b-t)**2 for a,b in zip(pi,slope))
  assert var<=T(1)/64 and var<=T(1)/16-t*t
  return var,slope
 V,Tc=variance(B);Vp=variance(P)[0];Vn=variance([D*u/S for u in C])[0]
 assert variance([D*u for u in pi])[0]<T('1e-90')
 num=den=T(0)
 for d,(_,w,r,*_) in zip(x,rows):
  a=(1+d*t)**2;u=d*d/a
  num+=w*u*(r/(mu*a)-1);den+=w*u*u
 a=min(T(1)/16-t*t,max(T(0),num/den)) if den else T(0)
 ans.update(mu=float(mu),center=float(center),t=float(t),V=float(V),a=float(a),Vp=float(Vp),Vn=float(Vn),mass=mass/(L*U*U),selfmass=shared/(2*L*U*U))
 return ans,(mu,center,t,V,a,Vp,Vn,pi,Tc,N/(N+22))
def price(d,model):
 mu,c,t,V,a,p,n,pi,tc,_=model
 x=norm(d)-c
 v=(1+t*x)**2
 assert abs(sum(w*(1+b*x)**2 for w,b in zip(pi,tc))-(v+V*x*x))<T('1e-46')
 return [mu*(v+coef*x*x) for coef in [0,V,a,p,n]]
def issue(z,xp,archive,active):
 f=np.repeat(xp[:,:,None],22,axis=2);params=[];models=[]
 for k in 'ABCI':
  for j in (range(17) if k=='I' else [-1]):
   subs=[r for t in archive for i,r in enumerate(t) if j in [-1,i]]
   rows=[a for r,_,_ in subs for a in r]
   rec,p=fit(rows,'ABC'.index(k if j<0 else 'B'),sum(t for _,t,_ in subs),sum(t for _,_,t in subs),active)
   params.append(dict(signal=k,ticker=NAMES[j] if j>=0 else 'ALL',**rec));models.append(p)
 if active:
  for a,i in zip(*np.where(z[:,:,0]==1)):
   c=models[3+i];h=c[-1]
   m=models[1][0]
   p=[price(v,t) for v,t in zip(z[a,i,52:].tolist(),models[:3])]
   raw=price(int(z[a,i,53]),c)
   mix=[h*x+(1-h)*y for x,y in zip(raw,p[1])]
   f[a,i]=xp[a,i]*np.array([m,h*c[0]+(1-h)*m,*p[0],*p[1],*p[2],*mix],float)
 assert np.isfinite(f).all() and (f>0).all()
 return f,params
