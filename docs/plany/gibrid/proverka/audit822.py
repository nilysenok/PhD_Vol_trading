from run822B import *
seal('FREEZE822.txt')
assert (D/'RUN822_1.txt').read_bytes()==(D/'REPLAY822_1.txt').read_bytes()
for tag,key in [('totals',''),('days','date'),('yearpart','month'),('influence','ticker'),('gate','')]:
 def data(p):return load(p).set_index((keys if tag!='gate' else ['branch','h'])+['base','rule']+key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}822.csv');b=data(P/f'early_822/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),a.index.symmetric_difference(b.index))
 for name in a:
  if a[name].dtype.kind=='f':
   delta=abs(a[name]-b[name])
   print(tag,name,delta.max())
   assert (delta<=1.e-9*np.maximum(1,np.minimum(abs(a[name]),abs(b[name])))).all()
  else:pd.testing.assert_series_equal(a[name],b[name],check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
