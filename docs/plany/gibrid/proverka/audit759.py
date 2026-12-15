from run759 import *
seal('FREEZE759.txt')
assert (D/'RUN759_0.txt').read_bytes()==(D/'REPLAY759_0.txt').read_bytes()
for tag in ['gate','support','means','geometry']:
 key=['branch','h']+([] if tag=='gate' else ['block'])+(['signal'] if tag=='geometry' else [])
 def get(path):return load(path).set_index(key,verify_integrity=True).sort_index()
 a=get(D/f'{tag}759.csv');b=get(P/f'early_759/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 mx=rel=0.
 for col in a:
  if a[col].dtype.kind!='f':assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
  else:
   x=a[col].values;y=b[col].values;d=abs(x-y);den=np.minimum(abs(x),abs(y));ii=d>0
   assert np.all(d<=1e-11) and np.all(d<=den*1e-11),(tag,col,a[col].compare(b[col]))
   mx=max(mx,d.max())
   if ii.any():rel=max(rel,(d[ii]/den[ii]).max())
 print(tag,len(a),mx,rel,'PASS')
print('PASS')
