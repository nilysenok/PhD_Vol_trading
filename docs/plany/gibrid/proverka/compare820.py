from pre820 import *
seal('FREEZE820.txt')
assert (D/'ISSUE820_0.txt').read_bytes()==(D/'ISSUEREPLAY820_0.txt').read_bytes()
for tag,key in [('personal','ticker'),('scores','scope rule'),('groups','axis key'),('decision','')]:
 def data(p):return load(p).set_index((keys if key else ['branch','h'])+['channel']+key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}820.csv');b=data(P/f'early_820/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),a.index.symmetric_difference(b.index))
 for name in a:
  if a[name].dtype.kind=='f':
   delta=abs(a[name]-b[name])
   print(tag,name,delta.max())
   assert (delta<=1.e-9*np.maximum(1,np.minimum(abs(a[name]),abs(b[name])))).all()
  else:pd.testing.assert_series_equal(a[name],b[name],check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
