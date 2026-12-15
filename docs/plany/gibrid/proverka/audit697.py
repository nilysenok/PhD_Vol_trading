from pre697 import *
assert subprocess.run(['shasum','-a','256','-c','FREEZE697.txt'],cwd=D).returncode==0
for tag in ('coverage','personal','quarter','intervals','summary'):
 idx=['branch','h']+(['year','part'] if tag in ('intervals','summary') else ['quarter'])
 if tag in ('personal','intervals'):idx+=['ticker']
 def get(path):return pd.read_csv(path,keep_default_na=False,float_precision='round_trip').set_index(idx,verify_integrity=True).sort_index()
 a,b=get(D/(tag+'697.csv')),get(P/'early_697'/(tag+'.csv'))
 pd.testing.assert_index_equal(a.index,b.index)
 assert set(a)==set(b)
 print(tag,len(a))
 for c in a:
  if tag in ('coverage','summary'):
   np.testing.assert_array_equal(a[c],b[c]);print(c,'exact')
  else:
   x=a[c].to_numpy(dtype=float);y=b[c].to_numpy(dtype=float)
   np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
   np.testing.assert_equal(np.where(abs(x)>eps,np.sign(x),0),np.where(abs(y)>eps,np.sign(y),0))
   print(c,np.max(abs(x-y)))
print('PASS')
