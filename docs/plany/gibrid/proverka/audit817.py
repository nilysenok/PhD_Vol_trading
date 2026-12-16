from run817 import *
seal('FREEZE817.txt')
assert (D/'RUN817_0.txt').read_bytes()==(D/'REPLAY817_0.txt').read_bytes()
for tag in ['personal','panel']:
 def data(path):return load(path).set_index(keys+['rule']+(['ticker'] if tag=='personal' else []),verify_integrity=True).sort_index()
 a=data(D/f'{tag}817.csv');b=data(P/'early_817'/f'{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),set(a)^set(b)
 for name in a:
  if a[name].dtype.kind=='f':
   delta=abs(a[name]-b[name])
   print(tag,name,delta.max())
   assert (delta<=1.e-9*np.maximum(1,np.minimum(abs(a[name]),abs(b[name])))).all()
  else:pd.testing.assert_series_equal(a[name],b[name],check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
