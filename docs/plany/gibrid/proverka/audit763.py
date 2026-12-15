from run763 import *
seal('FREEZE763.txt')
assert (D/'RUN763_0.txt').read_bytes()==(D/'REPLAY763_0.txt').read_bytes()
for tag,key in [('files',['branch']),('annual',['branch','ticker','year']),('support',['branch','block','h','signal']),('geometry',['branch','block','signal','strong']),('gate',['branch','h','signal'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}763.csv');b=sort(P/f'early_763/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in ('rms','raw') and tag=='geometry':
   u=a[col].values;v=b[col].values
   d=abs(u-v);den=np.minimum(abs(u),abs(v));q=d>0
   print(tag,col,d.max(),(d[q]/den[q]).max() if q.any() else 0)
   assert np.all(d<=1e-11) and np.all(d<=1e-11*den)
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
