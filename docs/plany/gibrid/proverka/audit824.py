from pre824 import *
seal('PREFREEZE824.txt')
assert (D/'RUN824_0.txt').read_bytes()==(D/'REPLAY824_0.txt').read_bytes()
for tag,key in [('train','branch block h rule'),('support','branch block h'),('gate','branch h'),('history','branch block h ticker')]:
 def data(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}824.csv');b=data(P/f'early_824/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),a.index.symmetric_difference(b.index))
 for name in a:
  if a[name].dtype.kind=='f':
   delta=abs(a[name]-b[name])
   print(tag,name,delta.max())
   assert (delta<=1.e-9*np.maximum(1,np.minimum(abs(a[name]),abs(b[name])))).all()
  else:pd.testing.assert_series_equal(a[name],b[name],check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
