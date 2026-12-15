from run771 import *
seal('FREEZE771.txt')
assert (D/'RUN771_0.txt').read_bytes()==(D/'REPLAY771_0.txt').read_bytes()
for tag,key in [('support','branch block h'),('gate','branch h'),('moments','branch block h ticker part')]:
 def read(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=read(D/f'{tag}771.csv');b=read(P/f'early_771/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),len(a.index.difference(b.index)))
 for k in a:
  if a[k].dtype.kind=='f':
   err=(a[k]-b[k]).abs()
   assert (a[k].eq(0)==b[k].eq(0)).all()
   rel=err/np.minimum(a[k].abs(),b[k].abs())
   print(k,err.max(),rel.max())
   assert (err<=1e-11).all() and (k in 'dv dr di dropv dropr dropi'.split() or (rel.fillna(0)<=1e-11).all())
  else:assert a[k].equals(b[k]),(k,a[k].compare(b[k]))
 print(tag,len(a),'PASS')
print('PASS')
