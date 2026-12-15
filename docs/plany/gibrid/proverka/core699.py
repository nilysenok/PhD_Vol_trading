from core698 import *
import core698 as old
from scipy.linalg import helmert
REPLAY={a+b:'S'+c for a in 'SVA' for b,c in zip('EGD','RGD')}
REPLAY.update({k:k for k in 'UKJ'})
BASIS=helmert(17).T
def mul(x,y):return np.einsum('ij,j->i',x,y)
def solvers(g,H0):
 n=len(g);H1=H0.sum(1)
 B=BASIS
 D=np.column_stack([np.ones(n),B])
 A=np.einsum('ij,ik,kl->jl',D,H0,D)+22*np.eye(n)
 rhs=mul(D.T,g)
 base=rhs[0]/A[0,0]
 light=rhs[0]/(H1.sum()+22*17/18)
 assert abs(light)<=18*abs(base)/17+1.e-12
 free=solve(A,rhs,assume_a='pos')
 u=H1-H1.mean();norm=np.linalg.norm(u)
 w=u/norm if norm>1.e-12 else u*0.
 v=mul(B.T,w)
 both=solve(A[1:,1:],np.column_stack([rhs[1:]-base*A[1:,0],v]),assume_a='pos')
 one=both[:,0];other=both[:,1]
 orth=one if norm<=1.e-12 else one-other*(one.dot(v)/other.dot(v))
 steps=[(free[0],mul(B,free[1:])),(base,mul(B,one)),(base,mul(B,orth))]
 va=np.linalg.norm(steps[1][1]-steps[2][1])
 vals=[];details={};betas={}
 for code,(b,d) in zip('SVA',steps):
  assert abs(d.sum())<1.e-10
  z=d+b
  loading=d.dot(H1)
  grad=mul(H0,z)-g+22*(d+b/n)
  if code!='S':grad-=grad.mean()
  if code=='A' and norm>1.e-12:
   assert abs(loading)<1.e-9
   grad-=grad.dot(w)*w
  residual=abs(grad).max()/(1+abs(g).max())
  assert residual<=1.e-10
  Q=z.dot(mul(H0,z))/2-z.dot(g)+11*(b*b+d.dot(d))
  vals.append(Q)
  details[code]=dict(b=b,norm=np.linalg.norm(d),loading=loading,residual=residual,Q=Q,b0=base,bL=light,unorm=norm,VA=va)
  betas[code]=z
 vals.append(-base*rhs[0]/2)
 assert np.all(np.diff(vals)>=-1.e-9)
 return betas,details
def fresh(r,w,t):
 z=w[...,2]
 months=t.astype('datetime64[M]').astype(int)//3
 g=np.zeros((3,17));h=g.copy()
 for q in np.unique(months):
  y=r[months==q];x=z[months==q]
  centered=x-x.mean(0)
  g+=np.einsum('tih,tih->hi',y-y.mean(0),centered)/17
  h+=np.einsum('tih,tih->hi',centered,centered)*y.mean(0).T/17
 return g,np.eye(17)*h[:,:,None]
def fit_new(r,w,t,v,previous=None):
 g,M=fresh(r,w,t)
 if previous is None:
  previous,m=old.fit_new(r,w,t,v)
  baseline=m['S']
 else:previous,baseline=previous
 for a,b in zip((g,M),baseline):eq(a,b)
 sol={c:previous[REPLAY[c]] if c in REPLAY else (np.zeros((17,3,4)),np.zeros((3,4)),0.) for c in CODES}
 details=[]
 center=w[...,2].mean(0) if len(r) else np.zeros((17,3))
 eq(center,previous['SR'][0][:,:,1])
 for j,h in enumerate(H):
  bet,rows=solvers(g[j],M[j])
  for ch in 'SVA':
   rec=rows[ch]
   details.append(dict(channel=ch,h=h,**rec))
   for k in 'RLC':
    name=ch+k
    b,B,err=sol[name]
    b[:,j,0]=rec['bL'] if k=='L' else np.roll(bet[ch],int(k=='C'))
    b[:,j,1]=center[:,j]
    B[j,0]=rec['bL'] if k=='L' else rec['b']
    sol[name]=(b,B,max(err,rec['residual']) if k!='L' else 0.)
 return sol,details
def actions(w,beta):
 raw=np.einsum('tnhj,knhj->tnhk',w,beta)
 for j,code in enumerate(CODES):
  if code not in OLD:raw[...,j]=(w[...,2]-beta[j,:,:,1])*beta[j,:,:,0]
 raw=proj(raw)
 rad=abs(raw).max((1,2),keepdims=True)
 B=np.log(2.)
 a=raw*(B/np.maximum(rad,B))
 for v in [raw,a]:assert np.isfinite(v).all() and abs(v.sum(1)).max()<1.e-9
 return a,np.broadcast_to(rad>B,a.shape)
def issue(xp,t,beta):
 y,caps=actions(inputs(xp,t),beta)
 f=xp[:,:,:,None]*np.exp(y)
 assert np.isfinite(f).all() and (f>0).all()
 return f,caps
def compare_actions(sol,w):
 b=np.stack([sol[k][0] for k in CODES])
 v,_=actions(w,b)
 for n,ch in enumerate('SVA'):
  i=CODES.index(ch+'R')
  for code in [ch+k for k in 'LEGDC']+list('UKJ')+[k+'R' for k in 'SVA'[n+1:]]:
   j=CODES.index(code)
   change=abs(v[:,:,:,i]-v[:,:,:,j]).max()
   db=abs(b[i,:,:,0]-b[j,:,:,0]).max()
   assert change>1e-12 and (code in 'UK' or db>1e-12),(ch,code,change,db)
   yield dict(channel=ch,control=code,maximum=change,db=db)
