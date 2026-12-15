from run789 import *
seal('FREEZE789.txt')
assert (D/'RUN789_0.txt').read_bytes()==(D/'REPLAY789_0.txt').read_bytes()
for tag,key in [('files','branch'),('annual','branch ticker year'),('detail','branch block ticker rule'),('decision','branch block rule ref'),('gate','branch rule ref')]:
 def sort(p):
  t=load(p)
  return t.set_index(key.split(),verify_integrity=True).sort_index()
 a=sort(D/f'{tag}789.csv');b=sort(P/f'early_789/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 err=0.
 for col in a:
  if col in 'low high weight trainvar testvar gain'.split():
   x=a[col];y=b[col]
   assert np.sign(x).equals(np.sign(y)) or (np.sign(x)==np.sign(y)).all()
   assert (abs(x-y)<=1e-11*np.maximum(1,np.minimum(abs(x),abs(y)))).all()
   err=max(err,abs(x-y).max())
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),err,'PASS')
print('PASS')
