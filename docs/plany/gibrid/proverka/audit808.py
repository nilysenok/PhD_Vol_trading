from run808 import *
seal('FREEZE808.txt')
assert (D/'RUN808_0.txt').read_bytes()==(D/'REPLAY808_0.txt').read_bytes()
for tag,key in [('detail','branch block ticker'),('blocks','branch block'),('gate','branch channel')]:
 def data(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}808.csv');b=data(P/f'early_808/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in 'n t a A A0 R R0 S D Z YS absA absR absS absDiff'.split() and tag=='detail':
   x=a[col].to_numpy();y=b[col].to_numpy();d=abs(x-y)
   print(tag,col,d.max(),a.index[d.argmax()],sum(d>1e-11))
   assert (d<=1e-11*np.maximum(1,np.minimum(abs(x),abs(y)))).all()
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
