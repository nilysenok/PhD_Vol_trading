from run779 import *
seal('FREEZE779.txt')
assert (D/'RUN779_0.txt').read_bytes()==(D/'REPLAY779_0.txt').read_bytes()
for tag,key in [('gradient','branch block h signal ticker'),('gate','branch h signal role')]:
 def sort(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=sort(D/f'{tag}779.csv');b=sort(P/f'early_779/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in ['G','absx','absa','bound'] or col.endswith(('_min','_max','_abs')):
   err=(a[col]-b[col]).abs()
   print(col,err.max(),(err/np.maximum(1,a[col].abs())).max())
   assert (err<=1e-11*np.maximum(1,a[col].abs())).all()
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
