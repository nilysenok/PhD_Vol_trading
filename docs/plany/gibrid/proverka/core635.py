"""K638: conditional severity under binary events with matched direct means."""
from core634 import *
RULES='B XP T P OR'.split()+[s+l for s in 'PIB' for l in 'RLEGUC']
def concentration(x):
 mat=np.sort(x[:,OTHERS],axis=2)
 return mat[:,:,-1]>mat[:,:,:-1].sum(axis=2)
def flags(y,j,f):
 high=2*j>y
 hit=y>f
 return np.stack((high[:,OTHERS].any(2),high,hit,np.roll(hit,-1,axis=1),concentration(j),concentration(y)),axis=2)
def features(axes,days,issues,issued,jump):
 tri,op,closed,marks=calendar631(axes,days,issues)
 loc=issues.searchsorted(tri[:,0]);assert np.array_equal(issues[loc],tri[:,0])
 y,j=map(np.column_stack,zip(*(aligned(*ax,rows,tri[:,1]) for ax,rows in zip(axes,jump))))
 events=flags(y,j,issued[1][loc,:,1])
 x=np.zeros((*op.shape,8))
 x[:,:,0]=op;x[:,:,1]=closed
 a,b=np.where(op>=2)
 x[a,b,2:]=events[closed[a,b]+op[a,b]-1,b]
 return x,marks,tri
def pool(prior,obs):
 v=(22*prior+obs[1:])/(22+obs[0])
 q0,p,d0,d1,m=v
 assert min(v)>0 and abs(q0+p-1)<=1.e-11 and 0<p<1
 lo,hi=d0/q0,d1/p
 err=abs((1-p)*lo+p*hi-m)
 assert err<=1.e-11+1.e-10*m
 return v,np.array([p,lo,hi,m,err])
def solve(mem,c,key,params):
 s,v,i,b,Y,J,F=unpack(mem)
 assert (s<v).all() and (v<c).all() and (Y>=J).all() and (J>=0).all()
 dates,idx,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[idx];S=2*J>Y;Z=Y/F
 pi=(.5+fsum(w*S))/(1+fsum(w))
 prior=np.array([1-pi,pi,1-pi,pi,1.])
 weighted=np.column_stack([w,w*(~S),w*S,w*(~S)*Z,w*S*Z,w*Z])
 models={}
 def add(tag,ok):
  sums=np.array([[fsum(k) for k in weighted[ok&(i==j)].T] for j in range(17)])
  G,g=pool(prior,sums.sum(0))
  out=[]
  for j in range(17):
   _,u=pool(G,sums[j]);out.append((g,u))
   params.append(dict(**key,ticker=NAMES[j],channel=tag[0],model=tag[1],z=tag[2],N=len(dates),last=str(v.max()) if len(v) else '',pi=pi,
                      mg=sums[:,0].sum(),mu=sums[j,0],ng=np.sum(ok&S),nu=np.sum(ok&S&(i==j)),
                      pg=g[0],g0=g[1],g1=g[2],gm=g[3],ge=g[4],pu=u[0],u0=u[1],u1=u[2],um=u[3],ue=u[4]))
  models[tag]=np.asarray(out)
 add(('*','E',0),np.ones(len(s),bool))
 for j,ch in enumerate('PIB'):
  for l,kind in enumerate('RL'):
   for z in range(2):add((ch,kind,z),b[:,2*j+l]==z)
 return len(dates),models
def factor(ch,m,base,control=False):
 if ch=='B':a,b=(1,0) if control else (0,1)
 else:a=b=int(ch=='I')
 change_p=ch=='B' or (ch=='P')!=control
 change_m=ch=='B' or (ch=='I')!=control
 p=base[:,a,0];lo=base[:,b,1];hi=base[:,b,2]
 D=(1-p)*lo+p*hi
 s=m[:,:,a,0] if change_p else p
 v=m[:,:,b,2] if change_m else hi
 N=(1-s)*lo+s*v
 assert np.min(D)>0 and np.min(N)>0
 return N/D,N
def predict(path,X,fitted):
 N,co=fitted
 pieces=[path];base=co['*','E',0]
 for idx,ch in enumerate('PIB'):
  def state(label,j):
   return np.where(X[:,:,j,None,None]>0,co[ch,label,1],co[ch,label,0])
  r=state('R',2+2*idx);l=state('L',3+2*idx)
  R,E=factor(ch,r,base)
  L=factor(ch,l,base)[0]
  C=factor(ch,r,base,True)[0]
  G,U=(r[:,:,j,3]/base[:,j,3] for j in range(2))
  raw=np.stack([R,L,E,G,U,C],axis=2)
  pieces.append(path[:,:,1,None]*np.where((N>=22)&(X[:,:,0,None]>=2),raw,1.))
 out=np.concatenate(pieces,axis=2)
 assert out.shape[-1]==23 and np.isfinite(out).all() and (out>0).all()
 return X,out
def calibration(axes,days,h,X,path,jump,fitted,key,cells,scores):
 co=fitted[1]
 details={}
 for j,(ds,y) in enumerate(axes):
  idx=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  row=days.searchsorted(ds[idx[:-h]])
  eligible=y[idx[h:]]>0
  row=row[eligible]
  Y,J=aligned(ds,y,jump[j],ds[idx[h:][eligible]])
  details[j]=(row,2*J>Y,Y/path[row,j,1])
 for idx,ch in enumerate('PIB'):
  brier=np.zeros((2,2));severity=np.zeros((2,2));total=events=alert=hits=0
  for j,(row,S,Z) in details.items():
   for z in (0,1):
    m=X[row,j,2+2*idx]==z
    count=m.sum();cnt=(m&S).sum();severitySum=fsum(Z[m&S])
    total+=count;events+=cnt
    if z:alert+=count;hits+=cnt
    cells.append(dict(**key,ticker=NAMES[j],channel=ch,z=z,n=count,events=cnt,s1=severitySum,s0=fsum(Z[m&~S])))
    for q,law in enumerate((co['*','E',0],co[ch,'R',z])):
     prob=law[j,:,0]
     brier[q]+=((S[m,None]-prob)**2).sum(0)
     severity[q]+=abs(severitySum-cnt*law[j,:,2])
  assert total>0
  scores.append(dict(**key,channel=ch,n=total,events=events,alert=alert,hits=hits,false=1-hits/alert if alert else np.nan,
                     **{'b'+str(q)+label:brier[q,j]/total for q in (0,1) for j,label in enumerate('gu')},
                     **{'e'+str(q)+label:severity[q,j]/events if events else np.nan for q in (0,1) for j,label in enumerate('gu')}))
