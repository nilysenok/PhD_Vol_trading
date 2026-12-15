from pre754 import *
def sign(x):return np.where(x>1.e-12,1,np.where(x< -1.e-12,-1,0))
def digest(y):return hashlib.sha256(y.astype('<f8',copy=False).tobytes()).hexdigest()
def measure(meta,s,f,path,actual):
 j,i,_,_,v=path.T
 a=actual.astype(float)
 w=1/(np.bincount(j)[j]*len(np.unique(j)))
 groups=[]
 if 'Q' not in meta['block']:
  for label,a0 in [('month',s[j].astype('datetime64[D]').astype('datetime64[M]').astype(str)),('ticker',np.asarray(NAMES)[i])]:
   for k in np.unique(a0):
    idx=a0==k
    wt=w[idx]/fsum(w[idx])
    groups.append((label,k,idx,wt))
 idx=np.unique(v,return_inverse=True)[1]
 for k,p in enumerate(phases):
  r,t=[q for q in range(3) if q!=k]
  y=a[:,k];z=y-.5*(a[:,r]+a[:,t])
  ref=(f[j,i,k,2]-y)**2
  for l,law in enumerate(rules):
   tag=dict(**meta,phase=p,rule=law)
   m=f[:,:,k,l]
   b=(m[j,i]-y)**2
   err=(m[j,i]-.5*(f[j,i,r,l]+f[j,i,t,l])-z)**2
   d=w*(ref-b)
   g=fsum(d)
   flips=np.count_nonzero(sign(g)!=sign(g-np.bincount(idx,weights=d)))
   row=dict(**tag,brier=fsum(w*b),err=fsum(w*err),yes=fsum(w*b*y),no=fsum(w*b*(1-y)),flips=flips,sha256=digest(m))
   assert abs(row['yes']+row['no']-row['brier'])<1.e-14
   parts=[dict(**tag,axis=ax,key=key,brier=fsum(wt*b[q]),err=fsum(wt*err[q])) for ax,key,q,wt in groups]
   yield m,row,parts
def decide(L,G):
 out=[];q=pd.DataFrame(G)
 for (br,h,sig),x in pd.DataFrame(L).groupby(['branch','h','phase']):
  t=q[(q.branch==br)&(q.h==h)&(q.phase==sig)&(q.axis=='ticker')]
  p=t.pivot(index='key',columns='rule',values=['brier','err'])
  assert len(p)==17
  for r,c in zip('EUH',['AW','AEW','AEWU']):
   votes=[]
   for blk,z in x.groupby('block',sort=False):
    a=z.set_index('rule')[['brier','err']]
    votes.append(bool((a.loc[list(c)]-a.loc[r]>1.e-12).all().all()))
   count=sum(min(p.loc[k,(m,l)]-p.loc[k,(m,r)] for m in ['brier','err'] for l in c)>1.e-12 for k in p.index)
   out.append(dict(branch=br,h=h,phase=sig,rule=r,wins=sum(votes[:-1]),outer=int(votes[-1]),names=count,passed=int(votes[-1] and 4*sum(votes[:-1])>=3*(len(votes)-1) and count>=9)))
 return out
