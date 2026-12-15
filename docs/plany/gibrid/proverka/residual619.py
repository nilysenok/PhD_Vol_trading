from base619 import *
import run618
own=load(D/'params619.csv').set_index(rows)
other=load(A/'params.csv').set_index(rows)
prior=None
worst=0.;checks=0
for meta,days,block,axes,pack,F in run618.generate(False):
 br,blk=meta.values()
 if prior!=br:mem={h:[] for h in H};prior=br
 state=replay(axes,days[0])
 for h in H:
  path=F[h][:,:,[0,1,2,3,5]]
  x=model(path,openings(axes,days,path,h,state)[0])
  if mem[h]:
   s,v,xx,r=map(np.concatenate,zip(*mem[h]))
   _,idx,n=np.unique(s,return_inverse=True,return_counts=True)
   assert max(v)<days[0]
   for j,rule in enumerate(RULES[5:]):
    key=(br,blk,h,rule)
    for beta in (own.loc[key,'beta'],other.loc[key,'beta']):
     val=abs(fsum(xx[:,j]/n[idx]*(1-r*np.exp(-beta*xx[:,j])))+22*beta)
     assert val<=1.e-9
     checks+=1;worst=max(worst,val)
  if 'Q' in blk:mem[h].append(examples(axes,days,h,x,path[:,:,4]))
print('gradient PASS',checks,worst)
