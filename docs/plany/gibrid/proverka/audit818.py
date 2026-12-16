from run818 import *
seal('FREEZE818.txt')
assert (D/'RUN818_0.txt').read_bytes()==(D/'REPLAY818_0.txt').read_bytes()
for tag in ['personal','support','gate']:
 def data(path):return load(path).set_index((['branch','h','channel'] if tag=='gate' else keys)+(['ticker'] if tag=='personal' else []),verify_integrity=True).sort_index()
 a=data(D/f'{tag}818.csv');b=data(P/'early_818'/f'{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),set(a)^set(b)
 for name in a:
  if a[name].dtype.kind=='f':
   delta=abs(a[name]-b[name])
   print(tag,name,delta.max())
   assert (delta<=1.e-9*np.maximum(1,np.minimum(abs(a[name]),abs(b[name])))).all()
  else:pd.testing.assert_series_equal(a[name],b[name],check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
