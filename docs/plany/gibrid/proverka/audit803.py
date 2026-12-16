from pre803 import *
seal('PREFREEZE803.txt')
assert (D/'PRE803_0.txt').read_bytes()==(D/'PREPLAY803_0.txt').read_bytes()
for tag,key in [('support','branch block h'),('personal','branch block h ticker'),('gate','branch h')]:
 def data(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}803.csv');b=data(P/f'early_803/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in ['balance','error']:
   x=a[col].to_numpy();y=b[col].to_numpy();d=abs(x-y)
   print(tag,col,d.max(),a.index[d.argmax()],sum(d>1e-11))
   assert (d<=1e-11*np.maximum(1,np.minimum(abs(x),abs(y)))).all()
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
