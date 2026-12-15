from core781 import NAMES,np,judge,sign
from fractions import Fraction as F
U=10**12
parts='FLGAJ'
def response(old,now,Y,b):
 co=[F(float(x))/F(float(y)) for x,y in zip(old,now)]
 M=sum(co)/len(co)
 out=[]
 for p,y,v,t in zip(old,Y,b,co):
  w=F(float(y))/F(float(p))
  assert v==round(U*(w*t-1))
  l=round(U*(w-1));g=round(U*w*(M-1));j=v-l-g
  assert abs(j-U*w*(t-M))<=F(3,2)
  out.append([v,l,g,l+g,j])
 return np.array(out,object).T
def factors(a):
 return np.stack([a.sum(-1,keepdims=True)-a,17*a-a.sum(-1,keepdims=True)],axis=-2)
def split(a,b,d,t):
 # shape n x 17 and n x 5 x 17
 m=len(d);assert a.shape==(m,17) and b.shape==(m,5,17)
 left=factors(a)
 step=b[:,:,None,:]*left[:,None,:,:]
 sums=step.sum(0);sx=left.sum(0);sy=b.sum(0)
 total=m*sums-sy[:,None,:]*sx[None,:,:]
 start={};hits={}
 for i,(u,v) in enumerate(zip(d,t)):
  assert u<v and u not in start
  start[u]=i
  for x in [u,v]:hits.setdefault(x,[]).append(i)
 touched={x:[] for x in hits}
 touch=np.zeros_like(total);nt=0
 for i,v in enumerate(t):
  if v in start:
   j=start[v]
   delta=(b[i]-b[j])[:,None,:]*(left[i]-left[j])[None,:,:]
   touch+=delta;nt+=1
   for x in {d[i],t[i],d[j],t[j]}:touched[x].append(delta)
 deleted=[]
 for date,rows in hits.items():
  n=m-len(rows)
  x=sx-left[rows].sum(0);y=sy-b[rows].sum(0)
  drop=n*(sums-step[rows].sum(0))-y[:,None,:]*x[None,:,:]
  val=drop-touch+sum(touched[date])
  k=n*(n-1)//2-nt+len(touched[date])
  assert k>=0 and (k or not val.any())
  deleted.append((date,k,val.sum(-1)))
 return (m*(m-1)//2,nt,total,touch,deleted)
def analyze(a,b,d,t):
 k,r,S,T,deleted=split(a,b,d,t)
 result=[];names=[]
 W=S-T
 for q in [S,T,W,*[z for date,m,z in deleted]]:
  assert (q[3]==q[1]+q[2]).all() and (q[0]==q[3]+q[4]).all()
 for i,part in enumerate(parts):
  for j,channel in enumerate('XI'):
   g,h,y=sum(S[i,j]),sum(T[i,j]),sum(W[i,j])
   bad=sum(int(m==0 or z[i,j]*y<=0) for date,m,z in deleted)
   result.append(dict(channel=channel,part=part,n=len(a),k_all=k,k_touch=r,k_apart=k-r,all=g,touch=h,apart=y,days=len(deleted),bad=bad,min_k=min((m for date,m,z in deleted),default=0),Z=sign(y) if not bad else 0))
  for nm,x,y in zip(NAMES,*W[i]):names.append(dict(part=part,ticker=nm,X=x,I=y))
 return result,names
