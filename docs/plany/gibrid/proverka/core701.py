from core699 import *
import core699 as old699
REPLAY={a+'L':'VR' for a in 'SVA'}
REPLAY.update(U='SR',K='SG',J='SE')
EYE=np.eye(17)
E=(1-EYE)/16
P0=EYE-1/17
IJ=np.triu_indices(17,1)
a4,b4,c4,d4=np.array(list(combinations(range(17),4))).T
def slope(x,y):
 assert len(x)>=126 and np.ptp(x)>0
 X=x-x.mean()
 return X.dot(y-y.mean())/X.dot(X)
def descriptors(axes,cut):
 index=[];logs=[];phi=[];count=[]
 for name,(d,r) in zip(NAMES,axes):
  before=d<cut
  d=d[before];r=r[before]
  assert (d[1:]>d[:-1]).all()
  ok=(r>0)&np.isfinite(r)
  if name=='IRAO':ok&=d!=BAD
  x=np.zeros(len(d));x[ok]=np.log(r[ok])
  pairs=ok[1:]&ok[:-1]
  phi.append(slope(x[:-1][pairs],x[1:][pairs]));count.append(int(pairs.sum()))
  index.append(d[ok]);logs.append(x[ok])
 days=index[0]
 for d in index[1:]:days=np.intersect1d(days,d,assume_unique=True)
 x=np.array([v[d.searchsorted(days)] for d,v in zip(index,logs)])
 market=np.array([slope(np.median(np.delete(x,j,axis=0),axis=0),x[j]) for j in range(17)])
 records=[dict(ticker=name,nphi=count[j],phi=phi[j],nmarket=len(days),market=market[j]) for j,name in enumerate(NAMES)]
 return np.array(phi),market,records
def entropy(target):
 assert np.all(target>0)
 scale=np.sqrt(target/16)
 for i in range(500):
  A=np.outer(scale,scale);np.fill_diagonal(A,0.)
  degree=A.sum(1)
  if abs(target-degree).max()<2.e-14:break
  scale*=np.sqrt(target/degree)
 else:raise ArithmeticError('degree convergence')
 assert abs(target-degree).max()<1.e-11
 v=np.log(A+EYE)
 checks=[v[a4,b4]+v[c4,d4],v[a4,c4]+v[b4,d4],v[a4,d4]+v[b4,c4]]
 assert np.ptp(checks,axis=0).max()<1.e-10
 return A
def networks(phi,market):
 S=abs(np.subtract.outer(phi,phi));V=abs(np.subtract.outer(market,market))
 def normalize(delta):
  w=np.exp(-delta)-EYE
  return w*(17/w.sum())
 a,b,c=map(normalize,[S,V,S+V])
 out={}
 for ch,W,X in zip('SVA',(a,b,c),(b,a,(a+b)*.5)):
  for k,y in zip('REGDC',(W,E,entropy(W.sum(1)),np.roll(W,(1,1),axis=(0,1)),X)):
   assert np.all(y[IJ]>0) and np.all(y.diagonal()==0)
   eq(y,y.T);eq(y.sum(),17.)
   out[ch+k]=y
 return out
def lap(W):return np.diag(W.sum(1))-W
def terms701(g,M,W,h,key):
 L=lap(W)
 spectrum=np.linalg.eigvalsh(L)
 assert abs(spectrum[0])<1.e-10 and spectrum[1]>0 and abs(spectrum.sum()-17)<1.e-10
 assert np.min(np.diag(M))>0.
 b0=g.sum()/(22+M.sum())
 rhs=g-b0*M.sum(1)
 m=22*np.eye(16)+np.einsum('ij,ik,kl->jl',BASIS,M+22*L,BASIS)
 d=mul(BASIS,solve(m,mul(BASIS.T,rhs),assume_a='pos'))
 b=d+b0
 eq(d.sum(),0.);eq(b.mean(),b0)
 err=mul(P0,mul(M,b)-g)+22*(d+mul(L,d))
 residual=abs(err).max()/(1+abs(g).max())
 assert residual<=1.e-10
 energy=d.dot(mul(L,d))
 eq(energy,(W[IJ]*(d[IJ[0]]-d[IJ[1]])**2).sum())
 return b,dict(rule=key,h=h,b0=b0,norm=np.linalg.norm(d),energy=energy,low=spectrum[1],high=spectrum[-1],residual=residual)
def fit701(r,w,t,v,axes,cut,previous=None):
 g,M=fresh(r,w,t)
 if previous is None:
  previous,_=old699.fit_new(r,w,t,v)
  baseline=old.aggregate(r,w,t)['S']
 else:previous,baseline=previous
 for a,b in zip((g,M),baseline):eq(a,b)
 sol={c:previous[REPLAY[c]] if c in REPLAY else (np.zeros((17,3,4)),np.zeros((3,4)),0.) for c in CODES}
 if len(r)==0:return sol,[],{},[]
 phi,market,profiles=descriptors(axes,cut)
 net=networks(phi,market)
 center=w[...,2].mean(0)
 eq(center,previous['SR'][0][:,:,1])
 rows=[]
 for code,W in net.items():
  b,B,_=sol[code]
  b[:,:,1]=center
  err=0.
  for j,h in enumerate(H):
   x,d=terms701(g[j],M[j],W,h,code)
   rows.append(d)
   b[:,j,0]=x;B[j,0]=d['b0']
   err=max(err,d['residual'])
  sol[code]=(b,B,err)
 for ch in 'SVA':
  assert abs(np.linalg.eigvalsh(lap(net[ch+'R']))-np.linalg.eigvalsh(lap(net[ch+'D']))).max()<1.e-10
 for i,j in (('SE','VE'),('SE','AE'),('SC','VR'),('VC','SR')):np.testing.assert_equal(sol[i][0],sol[j][0])
 return sol,rows,net,profiles
def actions(w,beta):
 raw=np.einsum('tnhj,knhj->tnhk',w,beta)
 for j,code in enumerate(CODES):
  if code in CODES:raw[...,j]=(w[...,2]-beta[j,:,:,1])*beta[j,:,:,0]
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
   assert change>1e-12 and db>1e-12,(ch,code,change,db)
   yield dict(channel=ch,control=code,maximum=change,db=db)
