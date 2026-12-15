from score643 import *
ref=load(D/'freeze643.csv').set_index(rows)
out=[]
for meta,days,block,axes,pack,F in generate():
 for h in H:
  for i,r in enumerate(RULES):
   z=F[h][:,:,i]
   assert sha(z)==ref.loc[meta['branch'],meta['block'],h,r].sha256
   if i>=5:
    par=F[h][:,:,RULES.index(r[0]+'C')]
    a=(z!=par).sum(0)
    for k,name in enumerate(NAMES):out.append(dict(**meta,h=h,rule=r,ticker=name,changed=a[k]))
write('strict',out)
print('PASS',len(out))
