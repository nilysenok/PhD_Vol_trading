from base624 import *
import run618
own=load(D/'params624.csv').set_index(rows)
other=load(A/'params.csv').set_index(rows)
prior=None
worst=0.;checks=0
for meta,days,block,axes,pack,F in run618.generate(False):
 br,blk=meta.values()
 if prior!=br:
  mem={h:[] for h in H};prior=br
  grid=states(read(2016 if br=='full' else 2018))
 for h in H:
  path=F[h][:,:,[0,1,2,3,5]]
  x=model(path,features(grid,days,graph(grid,days[0],h))[0])
  if mem[h]:
   s,v,xx,r=map(np.concatenate,zip(*mem[h]))
   ok=xx[:,0]>0;xx=xx[ok];r=r[ok];s=s[ok]
   _,idx,n=np.unique(s,return_inverse=True,return_counts=True)
   assert max(v)<days[0]
   w=1/n[idx]
   mu=np.average(xx,axis=0,weights=w)
   sig=np.sqrt(np.average((xx-mu)**2,axis=0,weights=w))
   sig[np.ptp(xx,axis=0)==0]=0
   z=normed(xx,mu,sig)
   for rule in RULES[5:]:
    key=(br,blk,h,rule)
    X=np.column_stack([np.ones(len(r)),z[:,cols(rule)]])
    for source in (own,other):
     beta=np.array([source.loc[key,'b'+str(i)] for i in range(X.shape[1])])
     point=(1-r*np.exp(-np.einsum('ij,j->i',X,beta)))/n[idx]
     val=np.linalg.norm([22*b+fsum(x0*point) for x0,b in zip(X.T,beta)])
     assert val<=1.e-9,(key,val)
     checks+=1;worst=max(worst,val)
  if 'Q' in blk:mem[h].append(examples(axes,days,h,x,path[:,:,1]))
print('gradient PASS',checks,worst)
