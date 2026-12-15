"""K676 independent direct forecast horizon pair law."""
from core671 import *
from replay670 import xp_fixed
def series(raw,end):
 path=observations(raw,end)
 path.clean=np.zeros_like(path.valid)
 path.total=np.zeros_like(path.q)
 for i,ticker in enumerate(NAMES):
  sub=raw[(raw.ticker==ticker)&(raw.date<pd.Timestamp(end))].sort_values('date')
  pos=path.positions[i]
  path.clean[pos,i]=(sub.rv.to_numpy()>0)&((path.d[pos]!=BAD)|(ticker!='IRAO'))
  if len(pos)>22:
   path.total[pos[22:],i]=np.lib.stride_tricks.sliding_window_view(path.q[pos[:-1],i],22).sum(1)
 return path
def sample673(o,c,i,h):
 pos=o.positions[i];pos=pos[o.d[pos]<c]
 H=h+1
 if len(pos)<=H:return tuple(np.array([],dtype=int) for k in range(5))
 good=np.lib.stride_tricks.sliding_window_view(o.clean[pos,i],H+1).all(1)&o.valid[pos[:-H],i]&(o.q[pos[H:],i]>0)
 a=pos[:-H][good];b=pos[H:][good]
 X,N=o.q[a,i],o.N[a,i]
 x=(X-N)/(X+N)
 y=o.q[b,i]/N
 j=(22*o.q[b,i]>o.total[a,i]).astype(int)
 assert np.all((o.d[a]<o.d[b])&(o.d[b]<c))
 return a,b,x,y,j
def moments(x,y,j):
 cnt=np.bincount(j+2*(x>0),minlength=4)
 spread=[np.ptp(t) if len(t) else 0. for t in (abs(x[x<0]),x[x>0])]
 ok=min(cnt)>0 and min(spread)>1.e-12
 obj=SimpleNamespace(x=x,y=y,j=j,count=cnt,spread=spread,ok=ok)
 if ok:
  obj.p=j.sum()/len(j);obj.m=np.array([fsum(y[j==k])/sum(j==k) for k in range(2)])
  obj.mu=fsum(y)/len(y)
  assert 0<obj.m[0]<=1<obj.m[1]
  assert abs(obj.mu-((1-obj.p)*obj.m[0]+obj.p*obj.m[1]))<1.e-12*obj.mu
 return obj
def contribution(p,m,mu,P,M):
 dp=P-p;dist=M-m
 return np.stack((dp*(m[1]-m[0]),(1-p)*dist[:,0]+p*dist[:,1],dp*(dist[:,1]-dist[:,0])),axis=1)/mu
def signal(a,q,mode):
 x=q.x
 if mode=='R':w=1-.5*abs(a[:,None]-x)
 elif mode=='U':w=1-.5*abs(abs(a[:,None])-abs(x))
 else:
  assert mode=='C'
  w=(np.sign(a[:,None])==np.sign(x)).astype(float)
 def weighted(z):return np.einsum('ij,j->i',w,z)
 n=np.stack((weighted(1.-q.j),weighted(q.j)),axis=1)
 P=(n[:,1]+22*q.p)/(22+n.sum(1))
 total=np.stack((weighted(q.y*(1-q.j)),weighted(q.y*q.j)),axis=1)
 M=(total+22*q.m)/(22+n)
 assert np.all((P>0)&(P<1)&(M[:,0]>0)&(M[:,0]<=1)&(M[:,1]>1))
 out=contribution(q.p,q.m,q.mu,P,M)
 ref=((1-P)*M[:,0]+P*M[:,1])/q.mu-1
 err=abs(out.sum(1)-ref)
 assert np.all(err<=1.e-11+1.e-10*abs(ref))
 return out,max(err,default=0.)
def verifyprice(xp,days,key,ref):
 for l,h in enumerate(H):
  row=ref.loc[key+(h,'XP')]
  assert len(days)==row.days and sha(xp[:,:,l])==row.sha256
def compute(obs,days,h,price):
 assert price.shape==(len(days),17) and np.all(price>0)
 pairs=[sample673(obs,days[0],i,h) for i in range(17)]
 laws=[moments(*p[2:]) for p in pairs]
 before=obs.d.searchsorted(days)-1
 X=np.zeros((len(days),17,19))
 can=all(q.ok for q in laws)
 for i,q in enumerate(laws):
  ok=(before>=0)&obs.valid[before,i]&can
  q.ready=int(ok.sum());q.error=0.
  if not ok.any():continue
  t=before[ok]
  u=obs.q[t,i];N=obs.N[t,i]
  a=(u-N)/(u+N)
  z=np.empty((len(t),3,6))
  z[:,:,1:4]=np.column_stack([np.log(price[ok,i]*1.e12/N),a,abs(a)])[:,None,:]
  for k,mode in enumerate('RUC'):
   r,err=signal(a,q,mode)
   z[:,:,[0,4,5][k]]=r
   if k==0:q.error=err
  X[ok,i,:18]=z.reshape(len(t),18);X[ok,i,18]=1
 return pairs,laws,X
