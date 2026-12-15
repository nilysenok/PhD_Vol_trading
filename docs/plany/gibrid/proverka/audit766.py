from run766B import *
seal('FREEZE766.txt')
assert (D/'RUN766_1.txt').read_bytes()==(D/'REPLAY766_1.txt').read_bytes()
for tag,key in [('geometry','branch block signal strong'),('support','branch block h signal'),('counts','branch block h signal side ticker'),('gate','branch h signal')]:
 def read(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=read(D/f'{tag}766.csv');b=read(P/f'early_766/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),len(a.index.difference(b.index)))
 for k in a:
  if k in ['raw','rms']:
   err=(a[k]-b[k]).abs()
   rel=err/np.minimum(a[k].abs(),b[k].abs())
   print(k,err.max(),rel.max())
   assert (err<=1e-11).all() and (rel.fillna(0)<=1e-11).all()
  else:assert a[k].equals(b[k]),(k,a[k].compare(b[k]))
 print(tag,len(a),'PASS')
print('PASS')
