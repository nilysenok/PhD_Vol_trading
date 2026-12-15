from pre700a import *
assert subprocess.run(['shasum','-a','256','-c','FREEZE700.txt'],cwd=D).returncode==0
for tag in ('profile','quarter','annual'):
 idx=['branch','h','channel','year' if tag=='annual' else 'quarter']
 if tag=='profile':idx+=['ticker']
 def get(path):return pd.read_csv(path,keep_default_na=False,float_precision='round_trip').set_index(idx,verify_integrity=True).sort_index()
 a,b=get(D/(tag+'700.csv')),get(P/'early_700'/(tag+'.csv'))
 pd.testing.assert_index_equal(a.index,b.index)
 assert set(a)==set(b)
 print(tag,len(a))
 for c in a:
  if tag=='annual' or c=='n' or (tag=='quarter' and c not in ('bound','margin')):
   np.testing.assert_array_equal(a[c],b[c]);print(c,'exact')
  else:
   x=a[c].to_numpy(dtype=float);y=b[c].to_numpy(dtype=float)
   np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
   np.testing.assert_equal(sign3(x),sign3(y))
   print(c,np.max(abs(x-y)))
print('PASS')
