from core815 import *
from core796 import fit
from core746 import label
length=dict(A=2,O=7,R=8,T0=10)
parents=dict(U='O',P='T0',M='R')
levels=list(length)+[k+'_'+mode for k in parents for mode in ('G','Dg','J','C')]
rules=['B','XP','T','P','OR']+levels+['Z'+k for k in levels]
def features(s,axes,b,x):
 d,y=history20(s,axes);ref=matrix(d,y,b,x)
 ok=ref[:,:,1]==2
 h=hinge(b,x)
 r=(x-b)/(x+b)
 a=np.where((ref[:,:,1]>0)[...,None],y,h[...,None]).reshape(*x.shape,4,5)
 z=norm(a,h[...,None,None])
 t=norm(a.mean(-1),h[...,None]);w=z.mean(-1);j=t-w
 def delta(v):return v[...,3]-v[...,:3].mean(-1)
 p=delta(w)
 o,u,c,v,e=np.moveaxis(z,-1,0)
 D=(o-e)*(u-v)*.5
 S=o*u+u*c+c*v+v*e
 E=((o+e)*(u+c+v)+2*(u*c+u*v+c*v))/3
 l0=(S-E-D).sum(-1)/32
 size=abs(D).sum(-1)/32
 U=delta(j)
 P=D.sum(-1)/32
 pairs=(d[:,:,None,:]==d[:,None,:,:]).all(-1)&ok[:,:,None]&ok[:,None,:]&~np.eye(17,dtype=bool)
 ct=pairs.sum(-1)
 assert np.array_equal(ct[ok],ref[:,:,2][ok])
 def avg(q):return np.einsum('tij,tj->ti',pairs,q)/np.maximum(ct,1)
 M=avg(p)
 for k,q in zip([5,8,11],[U,l0+P,M-p]):
  np.testing.assert_equal(signs(q[ok]),ref[:,:,k][ok])
 out=np.stack([r,abs(r),*np.moveaxis(t,-1,0),j.mean(-1),p/2,l0,size,U/2,(j[:,:,2]-j[:,:,[0,1,3]].mean(-1))/2,P,size,M/2,avg(abs(p))/2],axis=2)
 out[~ok]=0.
 return out,ref
def layout(i,j):
 ct=np.bincount(i,minlength=17);ids=np.flatnonzero(ct>=22)
 varied=np.zeros(16,bool);sizes=np.zeros(3,int)
 for k in ids:
  a=j[i==k]
  varied|=np.ptp(a,axis=0)>1e-12
  a=a-a.mean(0)
  for m,parent in enumerate(parents.values()):
   col=10+2*m
   u=np.column_stack((a[:,:length[parent]],a[:,col+1]))
   v=a[:,col]
   coeff=np.linalg.lstsq(u,v,rcond=1e-12)[0]
   sizes[m]+=np.linalg.norm(v-np.einsum('ij,j->i',u,coeff))>1.e-10
 return ct,ids,int(sum(varied)),sizes
def menu(b,x,q):
 return np.where((x-b)*(q-hinge(b,x))<0,b,x)
def aggregate(a,q):
 n=len(a)
 v=a[:,:,0]
 gamma=0.
 for _ in range(100):
  e=q*np.exp(-gamma*v)
  grad=22*gamma+(v*(1-e)).sum()/n
  if abs(grad)<1.e-12:return np.full((n,1),gamma),abs(grad)
  gamma-=grad/(22+(v*v*e).sum()/n)
 raise ValueError('common slope')
def capture(y,x,f):
 return np.column_stack([y,x,*[f[k] for k in parents.values()]]).copy()
assert len(set(rules))==37
