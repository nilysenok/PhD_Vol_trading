from run753 import *
seal('FREEZE753.txt')
assert (D/'REPLAY753_0.txt').read_bytes()==(D/'RUN753_0.txt').read_bytes()
issues=0
for tag,key in [('support',['branch','block','h','phase']),('gate',['branch','h','phase'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}753.csv');b=sort(P/f'early_753/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:
  if col in ['rms','mean','square','tail']:
   x=a[col].values;y=b[col].values
   d=abs(x-y)
   rel=np.divide(d,np.minimum(abs(x),abs(y)),out=np.zeros_like(d),where=np.minimum(abs(x),abs(y))>0)
   bad=(d>1.e-11)|(d>1.e-11*abs(x))|(d>1.e-11*abs(y))
   assert np.isfinite(x).all() and np.isfinite(y).all()
   print(col,'max abs',d.max(),'rel',rel.max(),'exceeded',bad.sum())
  else:bad=(a[col]!=b[col]).to_numpy()
  for i in np.flatnonzero(bad):print(a.index[i],col,a[col].iloc[i],b[col].iloc[i])
  issues+=bad.sum()
 print(tag,len(a),'shape confirmed')
assert not issues,issues
print('PASS')
