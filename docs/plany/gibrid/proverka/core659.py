"""K662. Collapse to grid of observed dates of realization × 51 tasks."""
from core657 import features,weight,map15,K,rho,dots,ii,hh,same_i,same_h,np,fsum,axis,NAMES,H,gains
from core657 import train as fit0
BASE='SVA'
M=['F0']+[s+m for s in BASE for m in 'REDKLU']
RULES=['B','XP','T','P','OR']+M
def controls(s):return RULES[:6]+[s+m for m in 'EDKLU']
def winner(L,s):return all(L[s+'R']+1e-10<L[m] for m in controls(s))
def project(a,b):
 v=b-a;den=np.dot(v,v)
 tied=den<=1.e-28
 lam=.5 if tied else np.clip(np.dot(b,v)/den,0.,1.)
 m=b-lam*v
 lower=min(a@m,b@m);r2=m@m
 residual=max(0.,r2-lower)
 assert residual<=1.e-12*(1+a@a+b@b)
 return m,dict(lam=lam,tied=bool(tied),minimum=lower,norm=np.sqrt(r2),square=r2,residual=residual,gap=r2-lower)
def grid(X,v,e,p,sign):
 d,k=np.nonzero(p>0)
 dates,j=np.unique(v[d,k],return_inverse=True)
 assert not np.isnat(dates).any()
 idx=np.full((len(dates),51),-1)
 idx[j,k]=d;assert (idx>=0).sum()==len(k)
 z=np.full_like(idx,-9);z[j,k]=sign[d,k]
 return dates,idx,z,e,X
def sample(g,s,i):
 dates,idx,z,e,X=g
 actual=np.flatnonzero(idx[:,i]>=0)
 split=len(actual)//2
 nb=np.flatnonzero({'S':np.arange(51)==i,'A':(hh==hh[i])&(ii!=ii[i]),'V':(hh!=hh[i])&(ii==ii[i])}[s])
 has=idx[np.ix_(actual,nb)]>=0
 if s=='A':has&=z[np.ix_(actual,nb)]==z[actual,i,None]
 hist=[]
 for zone in [np.arange(split),np.arange(split,len(actual))]:
  use=zone[has[zone].any(1)]
  u=actual[use];n=len(u)
  cnt=has[use].sum(1)
  j,k=np.nonzero(has[use]);k=nb[k]
  ws=1./(n*cnt[j]) if n else np.zeros(0)
  wo=np.full(n,1./n) if n else np.zeros(0)
  if n:assert abs(ws.sum()-1)<1e-13 and abs(wo.sum()-1)<1e-13
  hist.append((len(zone),dates[u],(idx[u[j],k],k,ws),(idx[u,i],np.full(n,i),wo)))
 return hist
def estimate(g,s,i,ok,measure=False):
 dates,idx,z,e,X=g
 (no,o,a,u),(nf,f,w,b)=sample(g,s,i)
 assert not len(o) or not len(f) or max(o)<min(f)
 N=min(len(o),len(f))
 good=ok and N>=2
 result=dict(total0=no,total1=nf,n0=len(o),n1=len(f),first0=str(o[0]) if len(o) else 'NaT',last0=str(o[-1]) if len(o) else 'NaT',first1=str(f[0]) if len(f) else 'NaT',last1=str(f[-1]) if len(f) else 'NaT',N=N,active=bool(good))
 terms={};mag=[]
 for key,(j,k,p) in zip('abuw',[a,b,u,w]):
  err=e[j,k]
  m=np.einsum('t,tj->j',p*err,X[j,k])
  terms[key]=m
  mag.append(np.sum(p*np.abs(err)))
  result['abs'+key]=mag[-1]
  result['rows'+key]=len(j)
  result.update({key+str(j):v for j,v in enumerate(m)})
 t=1/(5*(1+22/N+max(mag))) if good else 0.
 result['t']=t
 A,B,U,C=terms.values()
 out={}
 for name,l,r in [('R',A,B),('E',(A+C)/2,(U+B)/2),('K',A*np.eye(15)[0],B*np.eye(15)[0])]:
  m,meta=project(l,r)
  result.update({k+name:(v if ok else 0.) for k,v in meta.items()})
  out[name]=t*m
 out['D']=t*(A if s=='S' else (A+B)/2);out['L']=t*B
 if measure:
  result['bound']=t*(1-25*t/32)*result['squareR']
  for key,(j,k,p) in zip('ab',[a,b]):
   d=-np.einsum('ij,j->i',X[j,k],out['R'])
   val=-np.sum(p*(e[j,k]*d+rho(d)))
   assert val+1.e-12*(1+A@A+B@B)>=result['bound']
   result['gain'+key]=val
 return result,out
def train(X0,y,F,v,sign,measure=False):
 q=fit0(X0,y,F)
 X=map15(X0,'R')
 g=grid(X,v,q['e'],q['p'],sign)
 G={'F0':q['t']*q['G']['R']};params=[]
 for s in BASE:
  for m in 'REDKL':G[s+m]=np.zeros((51,15))
  for i in range(51):
   row,out=estimate(g,s,i,q['ok'],measure)
   params.append(dict(signal=s,ticker=NAMES[i%17],h=H[i//17],**row))
   for m,l in out.items():G[s+m][i]=l
  G[s+'U']=G[s+'R'][hh*17+(ii+1)%17]
 proj={k:dots(gm,X) for k,gm in G.items()}
 p=q['p']
 proj['F0']=q['t']*dots(q['G']['R'],X)
 size={k:np.sqrt(np.sum(p*a*a)) for k,a in proj.items()}
 cos={}
 for s in BASE:
  for m in [s+k for k in 'EDKLU']+['F0']:
   a,b=proj[s+'R'],proj[m];den=size[s+'R']*size[m]
   cos[s,m]=np.sum(p*a*b)/den if den else 0.
 return dict(base_g=q['G']['R'],base_t=q['t'],N=q['N'],n=q['n'],ok=q['ok'],size=size,cos=cos,G=G,params=params)
def issue(path,fit):
 x=map15(features(path),'R')
 z=np.stack([dots(fit['G'][m],x) for m in M],axis=0)
 z[0]=fit['base_t']*dots(fit['base_g'],x)
 assert (abs(z)<=.2).all()
 pred=np.concatenate([path,path[:,:,1:2]/(1.-z.transpose(1,2,0))],axis=2)
 assert np.isfinite(pred).all() and (pred>0).all()
 return pred,z
