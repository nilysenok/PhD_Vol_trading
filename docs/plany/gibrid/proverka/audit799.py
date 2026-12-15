from run799 import *
seal('FREEZE799.txt')
assert (D/'RUN799_0.txt').read_bytes()==(D/'REPLAY799_0.txt').read_bytes()
for tag,key in [('detail','branch block ticker'),('moments','branch block ticker h'),('blocks','branch block h'),('gate','branch h channel')]:
 def data(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}799.csv');b=data(P/f'early_799/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in ['U','D','absU','absD'] and tag=='moments':
   x=a[col].to_numpy();y=b[col].to_numpy();d=abs(x-y)
   print(tag,col,d.max())
   assert (d<=1e-11*np.maximum(1,np.minimum(abs(x),abs(y)))).all()
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
