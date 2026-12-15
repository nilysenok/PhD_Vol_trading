from core728 import PHI,H,NAMES,step,forecast,np,base,log,fsum
from core730 import target
CH='SRO'
FAM={k:k+'T' for k in CH}
RULES='B XP T P OR ST SG SP SF RT RG RP RF OT OG OP OF I B0 N'.split()
def overlap(x,y):
 b=np.sign(y)*np.minimum(abs(x),abs(y))
 return np.where(np.sign(x)==np.sign(y),b,0.),np.where(np.sign(x)!=np.sign(y),b,0.)
def transform(ab,a,b,o,ba,c,d):
 X=a-o;Y=b-o
 J=ab-a-b+o;K=ba-c-d+o
 x=X+J*.5;y=Y+J*.5
 np.testing.assert_allclose(x+y,ab-o,rtol=0.,atol=2.e-13)
 S,R=overlap(x,y);s,r=overlap(X,Y)
 assert (S*R==0).all()
 return np.tanh(.5*np.stack((S,R,.5*(J-K),s,r,.5*(ab-ba),ab-a,ab-o,.5*(J+K)),axis=-1))
def replay(axes,days,q,v,start):
 st=np.zeros((5,17));st[2]=1/22;st[4]=v
 raw=[];k=[];first=[]
 for i,(ds,y) in enumerate(axes):
  stop=ds.searchsorted(days)
  ix=np.flatnonzero(y[:stop[0]]>0)[:22]
  j=int(ix[-1]+1) if len(ix)==22 else 0
  assert start[i]==j
  if j:st[0,i]=log(fsum(y[ix])/22)-1/44
  raw.append(y[j:stop[-1]] if j else np.array([]))
  k.append(stop-j if j else np.zeros(len(days),int))
  first.append(ds[np.maximum(stop-2,0)])
 idx=np.column_stack(k)
 buf=np.full((2+max(map(len,raw)),17),np.nan)
 for i,a in enumerate(raw):buf[2:2+len(a),i]=a
 trail=[st]
 for y in buf[2:]:trail.append(step(trail[-1],q,v,y))
 i=np.arange(17)
 prev=np.stack(trail)[np.maximum(0,idx-2),:,i].transpose(2,0,1)
 a=buf[idx,i];b=buf[idx+1,i];o=np.full_like(a,np.nan)
 ok=(idx>=2)&np.isfinite(a)&np.isfinite(b)&(a>=0)&(b>=0)
 left=[step(prev,q,v,y) for y in (a,b,o)]
 states=[step(left[j],q,v,y) for j,y in [(0,b),(0,o),(2,b),(2,o),(1,a),(1,o),(2,a)]]
 result={};actual={}
 for h in H:
  logs=[np.log(forecast(s,v,h)) for s in states]
  z=transform(*logs)
  z[~ok]=0.
  assert (z[ok&(a==b)][:,[2,5]]==0).all() and np.isfinite(z).all()
  result[h]=z
  actual[h]=logs[0]
 return ok,np.column_stack(first),result,actual
def root(z,r,w):
 def f(t):return 22*t+np.sum(w*z*(r-1/(1+t*z)))
 if f(0.)==0:return 0.
 a,b=-.5,.5
 if f(a)>=0:return a
 if f(b)<=0:return b
 for _ in range(64):
  m=(a+b)/2
  if f(m)>0:b=m
  else:a=m
 return .5*(a+b)
