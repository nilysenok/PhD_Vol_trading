from release756 import *
seal('FREEZE756.txt')
assert (D/'RUN756_0.txt').read_bytes()==(D/'REPLAY756_0.txt').read_bytes()
for tag,key in [('moments',['branch','block','signal','axis','key']),('decision',['branch','signal'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}756.csv');b=sort(P/f'early_756/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:
  if col in fields:
   assert a[col].isna().equals(b[col].isna())
   x=a[col].dropna();y=b[col].dropna()
   diff=abs(x-y);den=np.minimum(abs(x),abs(y))
   print(col,len(x),diff.max(),(diff/den).max())
   bad=diff>1.e-11*np.minimum(den,1)
   assert not bad.any(),(x[bad],y[bad])
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
