from pre740 import D,P,pd,load,frozen,np
frozen('FREEZE741.txt')
assert (D/'REPLAY741_0.txt').read_bytes()==(D/'RUN741_0.txt').read_bytes()
for tag,more in [('summary',[]),('axes',['rule']),('spectrum',['kind','j']),('special',[]),('pairs',['a','b'])]:
 keys=['branch','block','h']+more
 l=load(D/f'{tag}741.csv').set_index(keys,verify_integrity=True).sort_index()
 r=load(P/f'early_741/{tag}.csv').set_index(keys,verify_integrity=True).sort_index()
 print(tag,len(l),set(l)-set(r),set(r)-set(l))
 assert l.index.equals(r.index)
 assert set(r)<=set(l) and set(l)-set(r)<={'zstable'}
 for k in r:
  if k in ['dot','train','now','peak','rms','value','error','spread','reconstruction']:
   print(tag,k,'max',abs(l[k]-r[k]).max())
   np.testing.assert_allclose(l[k],r[k],rtol=1.e-9,atol=1.e-9,equal_nan=True)
  else:
   pd.testing.assert_series_equal(l[k],r[k],check_exact=True,check_dtype=False)
 print(tag,'PASS')
print('PASS')
