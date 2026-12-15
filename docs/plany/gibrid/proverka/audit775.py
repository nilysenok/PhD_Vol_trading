from run775 import *
seal('FREEZE775.txt')
assert (D/'RUN775_0.txt').read_bytes()==(D/'REPLAY775_0.txt').read_bytes()
for tag,key in [('geometry','branch block signal strong'),('support','branch block h signal'),('counts','branch block h side ticker'),('gate','branch h signal')]:
 def read(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=read(D/f'{tag}775.csv');b=read(P/f'early_775/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),len(a.index.difference(b.index)))
 for k in a:
  if k in ['raw','rms']:
   err=(a[k]-b[k]).abs()
   rel=err/np.minimum(a[k].abs(),b[k].abs())
   print(k,err.max(),rel.max())
   assert (err<=1e-11).all() and (rel.fillna(0)<=1e-11).all()
  elif tag=='counts' and k in [p+i for p in 'rt' for i in ['',*'0123456']]:
   err=(a[k]-b[k]).abs()
   assert (err<=1e-11*np.maximum(1,a[k].abs())).all()
   print(k,err.max(),(err/np.maximum(1,a[k].abs())).max())
  else:assert a[k].equals(b[k]),(k,a[k].compare(b[k]))
 print(tag,len(a),'PASS')
print('PASS')
