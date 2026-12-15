from compare730 import *
from score730 import targets
def audit():
 frozen('FREEZE730.txt')
 prev=load(A/'decomposition.csv')
 curr=load(A/'decomposition_main.csv')
 assert set(prev.signal)=={'U','AR','AL'} and set(curr.signal)=={'AR','TR','MR'}
 print('removed',len(prev[prev.signal!='AR']),'added',len(curr[curr.signal!='AR']))
 sig=load(D/'freeze730.csv')
 terms=[];j=0
 for meta,days,block,axes,pack,F in generate():
  for h in H:
   g=F[h]
   for ir in range(len(RULES)):
    assert sha(g[:,:,ir])==sig.sha256[j]
    j+=1
   y=targets(block,days,h);ok=y>0
   r=np.where(ok,y/g[:,:,1],0.)
   m=lambda v: np.sum(v*ok,axis=0)/ok.sum(0)
   for label in ('U','AR','AL'):
    b=g[:,:,1]/g[:,:,RULES.index(label)]-1
    R,B=m(r),m(b)
    level=(1-R.mean())*B.mean()
    within=-m((r-R)*(b-B)).mean()
    between=-(R*B).mean()+R.mean()*B.mean()
    sorting=within+between
    cost=m(b-np.log1p(b)).mean()
    gain=m(np.log1p(b)-b*r).mean()
    assert abs(gain-level-sorting+cost)<1.e-11
    terms.append(dict(**meta,h=h,signal=label,level=level,within=within,between=between,sorting=sorting,cost=cost,gain=gain))
 table('original',pd.DataFrame(terms),prev,['branch','block','h','signal'])
 assert not fail and j==810
 print('PASS')
audit()
