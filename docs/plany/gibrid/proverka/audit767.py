from pre767 import *
seal('PREFREEZE767.txt')
for tag,key in [('support','branch block h signal'),('gate','branch h signal')]:
 def read(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=read(D/f'{tag}767.csv');b=read(P/f'early_767/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),len(a.index.difference(b.index)))
 for k in a:
  if k in ['sigma','p','a','c','m']:
   err=(a[k]-b[k]).abs()
   rel=err/np.minimum(a[k].abs(),b[k].abs())
   print(k,err.max(),rel.max())
   assert (err<=1e-11).all() and (rel.fillna(0)<=1e-11).all()
  else:assert a[k].equals(b[k]),(k,a[k].compare(b[k]))
 print(tag,len(a),'PASS')
print('PASS')
