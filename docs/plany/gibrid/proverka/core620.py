"""K623 independent causal join by dates of observed responses."""
from core619 import *
RULES='B XP T P OR MR MK MC IR IK IC RR RK RC'.split()
def events(axes,days):
 # At each close, map each horizon to a unique old issue eligible in all 17 names.
 starts=np.stack([ds.searchsorted(days) for ds,y in axes])
 out={h:{} for h in H}
 for row,v in enumerate(days[:-1]):
  ids=starts[:,row]
  if not all(j<len(ds) and ds[j]==v and y[j]>0 for j,(ds,y) in zip(ids,axes)):continue
  for h in H:
   if min(ids)<h:continue
   j=axes[0][0][ids[0]-h]
   if j<days[0] or not all(ds[u-h]==j for u,(ds,_) in zip(ids,axes)):continue
   assert j<v and j not in out[h]
   out[h][j]=v
 return out
def refs(obs,days,h):
 g1,g2=[g for g in H if g!=h]
 m=sorted(set(obs[g1]).intersection(obs[g2]));own=sorted(obs[h])
 pair=np.array([(j,obs[g1][j],obs[g2][j]) for j in m],dtype='datetime64[D]').reshape(-1,3)
 solo=np.array([(j,obs[h][j]) for j in own],dtype='datetime64[D]').reshape(-1,2)
 for data in pair,solo:assert (np.diff(data,axis=1)>np.timedelta64(0,'D')).all() and (np.diff(data,axis=0)>np.timedelta64(0,'D')).all()
 i=pair[:,-1].searchsorted(days)-1
 k=solo[:,-1].searchsorted(days)-1
 dates=np.full((len(days),7),np.datetime64('NaT'),dtype='datetime64[D]')
 dates[i>=0,:3]=pair[i[i>=0]]
 dates[i>=1,3:5]=pair[i[i>=1]-1][:,[0,2]]
 dates[k>=0,5:]=solo[k[k>=0]]
 assert (np.isnat(dates)|(dates<days[:,None])).all()
 return dates
def decomposition(z,b):
 zm=z.mean(axis=1,keepdims=True);bm=b.mean(axis=1,keepdims=True)
 m=(zm-1)*bm;i=(z-zm)*(b-bm)
 return np.stack((np.broadcast_to(m,i.shape),i,i/zm),axis=2)
def pressure(axes,days,h,dates,issues,issued):
 g1,g2=[g for g in H if g!=h]
 def observed(g,j):
  present=~np.isnat(j)
  obs=np.zeros((len(days),17,3))
  if not present.any():return obs
  s=j[present]
  idx=issues.searchsorted(s);assert np.array_equal(issues[idx],s)
  y=np.column_stack([rv[d.searchsorted(s)+g] for d,rv in axes])
  assert (y>0).all() and np.isfinite(y).all()
  f=issued[g][idx]
  obs[present]=decomposition(y/f[:,:,3],np.log(f[:,:,2]/f[:,:,1]))
  return obs
 def pair(j):return (observed(g1,j)+observed(g2,j))/2.
 P=pair(dates[:,0]);K=observed(h,dates[:,5])
 C=np.roll(P,-1,axis=1);C[:,:,0]=pair(dates[:,3])[:,:,0]
 return np.stack((P,K,C),axis=3).reshape(len(days),17,9)
def model(path,H0):return g(np.log(path[:,:,2]/path[:,:,1])[:,:,None]*H0)
def solve(mem,c,tag,params):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,9))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 t,ix,n=np.unique(s,return_inverse=True,return_counts=True)
 beta=np.zeros(9)
 for j,rule in enumerate(RULES[5:]):
  b,rank,grad=optimize(x[:,j:j+1],r,1/n[ix],len(t)>=22)
  beta[j]=b[0]
  if len(t)>=22:
   err=abs(22*b[0]+fsum(x[:,j]*(1-r*np.exp(-b[0]*x[:,j]))/n[ix]))
   assert err<=1.e-9
  params.append(dict(**tag,rule=rule,n=len(r),dates=len(t),last=str(v.max()) if len(r) else '',beta=b[0],grad=grad))
 return beta
def calibrated(path,x,beta):
 F=np.concatenate([path,path[:,:,[4]]*np.exp(x*beta)],axis=2)
 assert F.shape[-1]==14 and np.isfinite(F).all() and (F>0).all()
 return F
