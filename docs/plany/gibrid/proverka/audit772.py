from run772 import *
seal('FREEZE772.txt')
assert (D/'RUN772_0.txt').read_bytes()==(D/'REPLAY772_0.txt').read_bytes()
for tag,key in [('support','branch block h signal'),('gate','branch h signal'),('moments','branch block h ticker part'),('compare','branch block h ticker')]:
 def read(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=read(D/f'{tag}772.csv');b=read(P/f'early_772/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),len(a.index.difference(b.index)))
 for k in a:
  if a[k].dtype.kind=='f':
   err=(a[k]-b[k]).abs()
   rel=err/np.minimum(a[k].abs(),b[k].abs())
   print(k,err.max(),rel.max())
   assert (err<=1e-11).all() and (k not in ['mu','minimum','beta'] or (rel.fillna(0)<=1e-11).all())
  else:assert a[k].equals(b[k]),(k,a[k].compare(b[k]))
 print(tag,len(a),'PASS')
print('PASS')
