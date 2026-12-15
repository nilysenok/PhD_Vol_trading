from base622 import *
import run618
own=load(D/'params622.csv').set_index(rows)
other=load(A/'params.csv').set_index(rows)
prior=None
worst=0.;checks=0
for meta,days,block,axes,pack,F in run618.generate(False):
 br,blk=meta.values()
 if prior!=br:
  mem={h:[] for h in H};prior=br
  dfx,ufx=fx(P,2016 if br=='full' else 2018)
 for h in H:
  path=F[h][:,:,[0,1,2,3,5]]
  x=model(path,fix(days,dfx,ufx)[1])
  if mem[h]:
   s,v,xx,r=map(np.concatenate,zip(*mem[h]))
   ok=xx[:,1]>0;xx=xx[ok];r=r[ok];s=s[ok]
   _,idx,n=np.unique(s,return_inverse=True,return_counts=True)
   assert max(v)<days[0]
   for j,rule in enumerate(['A','G']):
    key=(br,blk,h,rule)
    for source in (own,other):
     k=2 if rule=='A' else 5
     base=np.delete(xx,[1,8],axis=1)
     u,d=moments(base,1/n[idx])
     z=np.column_stack([np.ones(len(r)),convert(base-u,d)])[:,:k]
     beta=np.array([source.loc[key,'b'+str(i)] for i in range(k)])
     point=(1-r*np.exp(-np.einsum('ij,j->i',z,beta)))/n[idx]
     val=np.linalg.norm([22*b+fsum(x0*point) for x0,b in zip(z.T,beta)])
     assert val<=1.e-9,(key,val)
     checks+=1;worst=max(worst,val)
  if 'Q' in blk:mem[h].append(examples(axes,days,h,x,path[:,:,4]))
print('gradient PASS',checks,worst)
