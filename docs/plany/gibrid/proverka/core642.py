"""K645. Six external clocks on the private trading axes."""
from core636 import *
RULES='B XP T P OR'.split()+[s+l for s in 'FPR' for l in 'RLEGUC']
def pairs(R):
 y=R[:,:,:50].reshape(len(R),17,25,2)
 ok=np.isfinite(y).all(3)
 n=ok.sum(1,keepdims=True)-ok
 use=n>=8
 cnt=[use.sum(2)]
 for sign in [np.ones(17,int),(-1)**np.arange(17)]:
  z=np.where(ok[:,:,:,None],np.sign(y),0.).astype(int)*sign[None,:,None,None]
  a,b=np.moveaxis(z.sum(1,keepdims=True)-z,3,0)
  large=use&(a*a>=2*n)&(b*b>=2*n)
  masks=(use&(a*a>=4*n)&(b*b<n),large&(a*b>0),large&(a*b<0))
  cnt.extend(q.sum(2) for q in masks)
 result=np.stack(cnt,2)
 assert ((result[:, :,1:].reshape(len(R),17,2,3).sum(3))<=result[:,:,0,None]).all()
 return result
def clocks(count):
 event=np.where(count[:,0:1]==0,2,(count[:,1:]>0).astype(int))
 # Recover age by last nonzero label, without fitting any state path.
 t=np.arange(len(event))[:,None]
 last=np.maximum.accumulate(np.where(event>0,t,-1),axis=0)
 was=event[np.maximum(last,0),np.arange(6)]
 states=np.where(last<0,24,np.where(was==1,np.minimum(22,t-last),np.where(t==last,23,24)))
 return event,states
def records(dates,R,axes,upto):
 valid=dates<upto
 dates=dates[valid].copy()
 obs=pairs(R[valid].copy())
 out=[]
 for i,(ds,_) in enumerate(axes):
  q=ds[ds<upto].copy()
  idx=dates.searchsorted(q)
  assert (dates[idx]==q).all()
  seen=obs[idx,i]
  out.append((q,seen,*clocks(seen)))
 return out
def prefix(data,c):
 return [tuple(x[d<c].copy() for x in (d,*rest)) for d,*rest in data]
def inputs(days,data):
 y=np.zeros((len(days),17,14));y[:,:,8:]=24
 prev=np.full(y.shape[:2],np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(d,n,ev,st) in enumerate(data):
  pos=d.searchsorted(days)-1
  mask=pos>=0;l=pos[mask]
  y[mask,i,0]=n[l,0]
  y[mask,i,1]=1
  y[mask,i,2:8]=n[l,1:]
  y[mask,i,8:]=st[l]
  prev[mask,i]=d[l]
  assert (prev[mask,i]<days[mask]).all()
 return y,prev
def sample(axes,days,h,archive,base=None):
 out=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  start=ids[:-h];end=ids[h:]
  assert (end-start==h).all()
  d,_,e,_=archive[i]
  v=ds[end];s=ds[start];i0=d.searchsorted(s)-1
  assert (d[i0+h+1]==v).all() and (i0>=0).all()
  mask=y[end]>=0
  r=np.zeros(len(v)) if base is None else y[end]/base[days.searchsorted(s),i]
  out.append((s[mask],v[mask],e[i0+h+1][mask],r[mask]))
 return out
def pool(mem):
 if mem:return [tuple(map(np.concatenate,zip(*seq))) for seq in zip(*mem)]
 return [(np.empty(0,'datetime64[D]'),np.empty(0,'datetime64[D]'),np.zeros((0,6),int),np.empty(0)) for i in NAMES]
def collapse(x):return np.where((x==0)|(x==23),x,1)
def freq(archive,j,step=1,group=False):
 N=np.zeros((17,25,3),int)
 for i,(d,_,e,st) in enumerate(archive):
  src=st[:-step,j]
  if group:src=collapse(src)
  np.add.at(N[i],(src,e[step:,j]),1)
  assert N[i].sum()==max(0,len(d)-step)
 return N
def smooth(N,pi):
 m=(N.sum(0)-N)/16
 prior=(m+22*pi[:,None,:])/(22+m.sum(2,keepdims=True))
 T=(N+22*prior)/(22+N.sum(2,keepdims=True))
 return T
def propagate(T,h,group=False):
 post=np.zeros((17,25,25))
 post[:,:,0]=T[:,:,1];post[:,:,23]=T[:,:,2]
 a=np.arange(25)
 back=np.ones(25,int) if group else np.where(a<23,np.minimum(a+1,22),24)
 post[:,a,back]=T[:,:,0]
 assert abs(post.sum(2)-1).max()<1.e-12
 prob=T.copy()
 for _ in range(h):prob=np.einsum('ijk,ikl->ijl',post,prob)
 assert (prob>=0).all() and abs(prob.sum(2)-1).max()<1.e-12
 return prob
def train(archive,mem,h,c):
 assert all((d<c).all() for d,*_ in archive)
 seq=pool(mem)
 assert all((s<v).all() and (v<c).all() and (r>=0).all() for s,v,e,r in seq)
 ready=len(np.unique(np.concatenate([s for s,*_ in seq])))>=22
 params={}
 for j in range(6):
  N=freq(archive,j)
  pi=N.sum(1)+1;pi=pi/pi.sum(1,keepdims=True)
  hist=propagate(smooth(N,pi),h)
  if j<3:
   slow=propagate(smooth(freq(archive,j,1,True),pi),h,True)
   direct=smooth(freq(archive,j,h+1),pi)
  n=np.zeros((17,3),int);d=np.zeros_like(n,float)
  for i,(_,_,labels,r) in enumerate(seq):
   for k in range(3):
    mask=labels[:,j]==k
    n[i,k]=mask.sum();d[i,k]=fsum(r[mask])
  donor=((d.sum(0)-d)/16+22)/((n.sum(0)-n)/16+22)
  mu=(d+22*donor)/(n+22)
  for mode in ('REGUC' if j<3 else 'L'):
   label='FPR'[j%3]+mode
   params[label]=(j,pi,slow if mode=='G' else direct if mode=='E' else hist,n,donor if mode=='C' else mu,ready&(n.sum(1)>0))
 return params
def predict(path,X,fitted):
 F=np.empty((*X.shape[:2],len(RULES)))
 F[:,:,:5]=path
 out={}
 for k,rule in enumerate(RULES[5:],5):
  j,pi,mat,n,mu,ok=fitted[rule]
  st=X[:,:,8+j].astype(int)
  if rule[1]=='G':st=collapse(st)
  p=mat[np.arange(17),st].copy()
  if rule[1]=='U':
   p[:,:,:2]=(1-p[:,:,2:3])*(pi[:,:2]/pi[:,:2].sum(1,keepdims=True))
  assert (p>=0).all() and abs(p.sum(2)-1).max()<1.e-12
  out[rule]=p
  F[:,:,k]=np.where(ok,path[:,:,1]*((p*mu).sum(2)/(pi*mu).sum(1)),path[:,:,1])
 assert np.isfinite(F).all() and F.min()>0
 return F,out
