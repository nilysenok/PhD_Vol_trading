from base626 import *
params=load(D/'params626.csv').set_index(rows)
other=load(A/'params.csv').set_index(rows)
prior=None
checks=0;worst=0.;closest=1.;nonrobust=0
for key,days,block,axes,pack,F in generate():
 br,blk=key.values()
 if prior!=br:
  mem={h:[] for h in H};prior=br
  grid=states(read(2016 if br=='full' else 2018))
 for h in H:
  path=F[h][:,:,:5]
  x=model(path,features(grid,days,graph(grid,days[0],h))[0])
  if mem[h]:
   s,v,xx,r=map(np.concatenate,zip(*mem[h]))
   ok=xx[:,0]>0
   s,v,xx,r=s[ok],v[ok],xx[ok,1:],r[ok]
   _,idx,n=np.unique(s,return_inverse=True,return_counts=True)
   dates,vi=np.unique(v,return_inverse=True)
   assert max(v)<days[0]
   w=1/n[idx]
   for j,rule in enumerate(RULES[5:]):
    k=(br,blk,h,rule)
    t=xx[:,j];val=w*t*(1-r)
    cv=np.bincount(vi,weights=val)
    alt=fsum(cv)-cv
    full=fsum(cv)
    stable=bool((np.min(alt)>1.e-10 and full>1.e-10) or (np.max(alt)<-1.e-10 and full< -1.e-10))
    closest=min(closest,np.min(abs(abs(alt)-1.e-10)),abs(abs(full)-1.e-10))
    if not stable:nonrobust+=1
    for table0 in (params,other):
     row=table0.loc[k]
     assert bool(row.stable)==stable and abs(row.beta)<.5
     err=abs(22*row.beta+fsum(w*t*r)-fsum(w*t/(1+t*row.beta)))
     assert err<1.e-9
     checks+=1;worst=max(worst,err)
  if 'Q' in blk:mem[h].append(examples(axes,days,h,x,path[:,:,1]))
print('gradient and removals PASS',checks,worst,closest,nonrobust)
for t in (.1,-.1):
 r=1./(1+t)
 print(t,r-1.-np.log(r),t-np.log1p(t))
