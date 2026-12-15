from run747 import *
seal('FREEZE747.txt')
assert (D/'RUN747_0.txt').read_bytes()==(D/'REPLAY747_0.txt').read_bytes()
for tag,key in [('pairs','block i j'),('names','block ticker'),('geometry','block signal'),('decision','signal mode')]:
 def table(f):return load(f).set_index(['branch','h']+key.split(),verify_integrity=True).sort_index()
 a=table(D/f'{tag}747.csv');b=table(P/'early_747'/f'{tag}.csv')
 assert set(a)==set(b),(a.columns,b.columns)
 assert a.index.equals(b.index)
 for k in a:
  if k in ['energy','residual','ratio','lower','upper']:
   print(k,abs(a[k]-b[k]).max())
   np.testing.assert_allclose(a[k],b[k],rtol=1.e-9,atol=1.e-9)
  else:pd.testing.assert_series_equal(a[k],b[k],check_exact=True,check_dtype=False)
 print(tag,len(a),'PASS')
