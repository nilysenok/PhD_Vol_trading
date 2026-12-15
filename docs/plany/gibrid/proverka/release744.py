from generate744 import *
from math import fsum
def sign(x):return np.where(x>1.e-12,1,np.where(x< -1.e-12,-1,0))
def score(meta,s,f,w,a,tail):
 j,i,t,u,v=a.T
 y=tags(t,u,v)[:,marks.index(meta['signal'])]
 z=np.array([0,1,-1,0])[y]
 x=f[:,:,1]-f[:,:,2];base=w[:,:,1]-w[:,:,2]
 change=np.count_nonzero(abs(x-base)>1.e-12)
 x=x[j,i];base=base[j,i]
 wt=1./np.bincount(j)[j]/len(np.unique(j))
 brier=((f[j,i]-np.eye(4)[y])**2).sum(1)
 err=(x-z)**2
 diff=wt*((base-z)**2-err)
 total=fsum(diff)
 flips=int(np.sum(sign(total)!=sign(total-np.bincount(np.unique(v,return_inverse=True)[1],weights=diff))))
 rec=dict(**meta,brier=fsum(wt*brier),err=fsum(wt*err),flat=fsum(wt*(z==0)),wrong=fsum(wt*(x*z< -1.e-12)),cost=fsum(wt*x*x*(z==0)),changed=change,flips=flips,tail=tail,sha256=digest(f))
 g=[]
 if 'Q' not in meta['block']:
  for label,a0 in [('month',s[j].astype('datetime64[D]').astype('datetime64[M]').astype(str)),('ticker',np.asarray(NAMES)[i])]:
   for k in np.unique(a0):
    index=a0==k
    weight=wt[index]/fsum(wt[index])
    g.append(dict(**meta,axis=label,key=k,brier=fsum(weight*brier[index]),err=fsum(weight*err[index])))
 return rec,g
def run():
 seal('ISSUED744.txt')
 ref=load(D/'freeze744.csv');L=[];G=[];D0=[]
 for key,s,f,w,a,tail in generate():
  assert digest(f)==ref.sha256[len(L)]
  key['signal']=key.pop('marker')
  row,groups=score(key,s,f,w,a,tail)
  L.append(row);G.extend(groups)
 assert len(L)==810
 support=load(D/'support744.csv')
 assert support.active.all()
 q=pd.DataFrame(G)
 for (br,h,sig),x in pd.DataFrame(L).groupby(['branch','h','signal']):
  votes=[]
  for blk,z in x.groupby('block',sort=False):
   l=z.set_index('rule')[['brier','err']]
   votes.append(bool((l.loc[list('AEW')]-l.loc['H']>1.e-12).all().all()))
  t=q[(q.branch==br)&(q.h==h)&(q.signal==sig)&(q.axis=='ticker')]
  p=t.pivot(index='key',columns='rule',values=['brier','err'])
  assert len(p)==17
  count=int(((p.brier.W-p.brier.H>1.e-12)&(p.err.W-p.err.H>1.e-12)).sum())
  D0.append(dict(branch=br,h=h,signal=sig,wins=sum(votes[:-1]),outer=int(votes[-1]),names=count,passed=int(votes[-1] and 4*sum(votes[:-1])>=3*(len(votes)-1) and count>=9)))
 for tag,a in [('ledger',L),('groups',G),('decision',D0)]:output(tag,a)
 print('PASS')
if __name__=='__main__':run()
