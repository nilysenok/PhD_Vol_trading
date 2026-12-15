from core693 import *
import core693 as prior
from core697 import margin
OLD={'U':'VR','K':'U'}
CHANNELS=['S','V','A','SC','VC','AC','J']
def local(r,x):
 n=len(r)
 assert n and (r>=0).all() and np.isfinite(r).all()
 m=r.mean(axis=0)
 s=x-x.mean(0)
 g=np.einsum('ti,ti->i',r,s)
 B=np.diag(m*np.einsum('ti,ti->i',s,s))
 a=r.mean(1)
 if a.sum()>0:
  u=a/a.mean()
  y=x-np.average(x,axis=0,weights=u)
  weights=m/m.sum()
  Z=y[:,:,None]*np.eye(17)-(y*weights)[:,None,:]
  w=u[:,None]*m
  for ax in (0,1):eq((Z*w[:,:,None]).sum(ax),np.zeros_like(Z.sum(ax)))
  v=np.einsum('ti,ti->i',r,y)
  mat=np.einsum('ti,tj,t->ij',y,y,u)
  C=mat*(np.diag(m)-np.outer(m,weights))
 else:v=g.copy();C=B.copy()
 d=np.diff(x,axis=0)
 h=np.einsum('ti,ti->i',np.diff(r,axis=0),d)/4
 E=np.diag(np.einsum('ti,ti,ti->i',r[1:]+r[:-1],d,d)/8)
 return [(f/17,M/17) for f,M in [(g,B),(v,C),(h,E)]]
def features(w):
 return w[...,2],proj(w[...,3])
def aggregate(r,w,t):
 z,u=features(w)
 months=t.astype('datetime64[M]').astype(int)//3
 assert np.all(t[:-1]<t[1:])
 blocks={code:[np.zeros((3,17)),np.zeros((3,17,17))] for code in CHANNELS}
 for p in np.unique(months):
  mask=months==p
  for j in range(3):
   y=r[mask,:,j]
   for tag,xx in [('',z),('C',u)]:
    x=xx[mask,:,j]
    data=local(y,x)
    g=margin(y,x)[2]
    for i,k in enumerate([1,3]):eq(data[i][0],g[k,:17]*len(y)/17)
    for ch,(grad,hes) in zip('SVA',data):
     orig=blocks[ch+tag];orig[0][j]+=grad;orig[1][j]+=hes
   x=z[mask,:,j]
   blocks['J'][0][j]+=((y-1)*x).sum(0)/17
   blocks['J'][1][j]+=np.diag((x*x).sum(0))/17
 for g,B in blocks.values():
  assert np.isfinite(g).all() and np.isfinite(B).all()
  assert np.max(abs(B-B.swapaxes(1,2)))<1.e-10 and np.linalg.eigvalsh(B).min()>=-1.e-10
 return blocks
def step(code,x,g,M):
 b=np.zeros((17,4));theta=np.zeros(4)
 if code[-1] in 'GD':
  Q=M+22*(np.eye(17)-(1/18 if code.endswith('G') else 0))
  b[:,0]=solve(Q,g,assume_a='pos')
  if code.endswith('G'):theta[0]=b[:,0].sum()/18
  grad=np.einsum('ij,j->i',M,b[:,0])+22*(b[:,0]-theta[0])-g
  err=np.max(abs(grad))/(1+abs(g).max())
 else:
  b[:,0]=theta[0]=g.sum()/(22+M.sum())
  err=abs((M.sum()+22)*theta[0]-g.sum())/(1+abs(g.sum()))
 if not code.endswith('L'):b[:,1]=(x[-22:] if code.endswith('E') else x).mean(0)
 assert err<=1.e-10 and np.isfinite(b).all()
 return b,theta,err
def fit_new(r,w,t,v):
 assert len(r)==0 or len(r)>=22
 blocks=aggregate(r,w,t)
 if not len(r):return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in CODES},blocks
 z,u=features(w)
 sol={}
 for code in CODES:
  key=code if code.endswith('C') else code[0]
  fits=[]
  for j in range(3):
   if code in OLD:fits.append(solve_one(OLD[code],w[:,:,j],r[:,:,j]))
   else:
    x=(u if code.endswith('C') else z)[:,:,j]
    fits.append(step(code,x,blocks[key][0][j],blocks[key][1][j]))
  sol[code]=np.stack([b for b,t,e in fits],1),np.stack([t for b,t,e in fits]),max(e for b,t,e in fits)
 return sol,blocks
def actions(w,beta):
 z,u=features(w)
 raw=np.einsum('tnhj,knhj->tnhk',w,beta)
 for j,code in enumerate(CODES):
  if code not in OLD:raw[...,j]=((u if code.endswith('C') else z)-beta[j,:,:,1])*beta[j,:,:,0]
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
 for ch in 'SVA':
  i=CODES.index(ch+'R')
  for code in [ch+k for k in 'LEGDC']+list('UKJ'):
   j=CODES.index(code)
   yield dict(channel=ch,control=code,maximum=abs(v[:,:,:,i]-v[:,:,:,j]).max(),db=abs(b[i,:,:,0]-b[j,:,:,0]).max())
