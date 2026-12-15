from run778 import *
seal('FREEZE778.txt')
assert (D/'RUN778_0.txt').read_bytes()==(D/'REPLAY778_0.txt').read_bytes()
for tag,key in [('files',['branch']),('blocks',['branch','block']),('profiles',['branch','block','ticker','signal']),('gate',['branch','signal'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}778.csv');b=sort(P/f'early_778/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in ['net','absolute','peak']:
   err=(a[col]-b[col]).abs()
   print(col,err.max(),(err/np.maximum(1,a[col].abs())).max())
   assert (err<=1e-11*np.maximum(1,a[col].abs())).all()
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
