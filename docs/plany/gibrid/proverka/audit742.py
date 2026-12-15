from run742 import D,P,pd,load,seal,np
seal('FREEZE742.txt')
assert (D/'REPLAY742_0.txt').read_bytes()==(D/'RUN742_0.txt').read_bytes()
for tag,k in [('masks','branch block'),('coverage','branch block h ticker'),('decision','branch h signal'),('moments','branch block h base signal axis key')]:
 keys=k.split()
 l=load(D/f'{tag}742.csv').set_index(keys,verify_integrity=True).sort_index()
 r=load(P/f'early_742/{tag}.csv').set_index(keys,verify_integrity=True).sort_index()
 assert set(l)==set(r) and l.index.equals(r.index)
 print(tag,len(l))
 for k in r:
  if k in 'x A L C P lo hi covA covL covC covP b23 b12 b6 b3 b2'.split():
   print(k,'max',abs(l[k]-r[k]).max())
   np.testing.assert_allclose(l[k],r[k],rtol=1.e-11,atol=1.e-11,equal_nan=True)
  else:
   pd.testing.assert_series_equal(l[k],r[k],check_exact=True,check_dtype=False)
 print(tag,'PASS')
print('PASS')
