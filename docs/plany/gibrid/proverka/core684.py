"""K687. Every solve from unchanged rows, date keyed by target."""
from core683 import panel,train,augment,NAMES,H,np,pd
ID=22*np.eye(6)
KEYS='Al Au Aa'.split()
def check(err,right,tag,audit):
 mag=np.max(abs(err),axis=-1);rel=mag/(1+np.max(abs(right),axis=-1))
 assert np.isfinite(rel).all() and rel.max()<=1.e-8,(tag,rel.max())
 audit[tag]=mag.max();audit[tag+'_rel']=rel.max()
def solve(A,y,key,info):
 t=np.linalg.solve(A,y[...,None])[...,0]
 check(np.einsum('...ij,...j->...i',A,t)-y,y,key,info)
 return t
def initial(x,y,info):
 H=np.einsum('tni,tnj->nij',x,x);b=np.einsum('tni,tn->ni',x,y)
 L=H+ID;C=H.mean(0)+ID;m=b.mean(0)
 c=solve(C,m,'common',info)
 beta=solve(L,b+22*c,'base',info)
 return L,b,C,m,c,beta
def design(a,cut,h):
 data,ok=train(a,cut,h)
 assert ok and len(data)==17
 aug=augment(a,data,'A')
 v=np.unique(np.concatenate([t.v for t in data]))
 x=np.zeros((len(v),17,6));y=np.zeros((len(v),17))
 for i,(t,g) in enumerate(zip(data,aug)):
  assert np.all(t.s<t.v) and np.all(t.v<cut) and np.all(np.diff(t.v)>0)
  assert len(t.s)>=22 and 0<t.high<len(t.s)
  pos=v.searchsorted(t.v)
  x[pos,i]=g.d-g.mu;y[pos,i]=t.y-t.base
 return data,x,y,v
def flips(base,lo,hi):
 tol=1.e-10
 return np.where(abs(base)<=tol,-1,np.where(base>0,lo<=tol,hi>=-tol)).astype(int)
def paths(x,y,cache,info):
 L,b,C,m,c,beta=cache
 xx=x[...,None]*x[...,None,:];xy=x*y[...,None]
 H=L-xx
 allC=C-xx.mean(1);m2=m-xy.mean(1)
 cc=solve(allC,m2,'all',info)
 other=solve(allC[:,None]+xx/17,m2[:,None]+xy/17,'other',info)
 S=solve(H,b-xy+22*c,'S',info)
 V=solve(L,b+22*other,'V',info)
 B=solve(L,b+22*cc[:,None],'B',info)
 A=solve(H,b-xy+22*cc[:,None],'A',info)
 q=solve(L,x,'direction',info)
 dot=lambda a:(x*a).sum(-1,keepdims=True)
 den=1.-dot(q)
 assert den.min()>0.
 info['den']=den.min()
 s=q*(dot(beta)-y[...,None])/den
 cross=q*dot(B-beta)/den
 check(S-beta-s,s,'first',info)
 check(A-S-B+beta-cross,cross,'second',info)
 zero=~x.any(-1)
 if zero.any():
  check((S-beta)[zero],np.zeros(6),'zeroS',info)
  check((A-V)[zero],np.zeros(6),'zeroA',info)
 return S,V,A,B
def summary(key,x,y,cache,info):
 beta=cache[-1];S,V,A,B=paths(x,y,cache,info)
 cross=abs(A-S-B+beta).max(0);own=abs(B-V).max(0)
 pool=np.stack((S,V,A),0)
 dif=pool-beta
 low=pool.min(1);high=pool.max(1);peak=abs(dif).max(1);rms=np.sqrt((dif*dif).mean(1))
 flags=flips(beta,low,high)
 for i,name in enumerate(NAMES):
  for j,coef in enumerate(KEYS,3):
   row=dict(**key,ticker=name,coef=coef,base=beta[i,j],dates=len(x))
   for k,ch in enumerate('SVA'):
    for tag,a in zip(['min','max','abs','rms','flip'],[low,high,peak,rms,flags]):
     row[ch+tag]=a[k,i,j]
   yield dict(**row,interaction=cross[i,j],centre=own[i,j])
