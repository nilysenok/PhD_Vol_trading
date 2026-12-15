from pre696 import *
assert subprocess.run(['shasum','-a','256','-c','FREEZE696.txt'],cwd=D).returncode==0
exact='n undefined fragile common flip_d flip_l stable_l robust partial missing S V A date excluded passS passV passA'.split()
for key in ('profiles','changes','summary'):
 idx=['branch','year','h']+(['ticker'] if key!='summary' else [])
 def get(path):return pd.read_csv(path,keep_default_na=False,float_precision='round_trip').set_index(idx,verify_integrity=True).sort_index()
 a,b=get(D/(key+'696.csv')),get(P/'early_696'/(key+'.csv'))
 pd.testing.assert_index_equal(a.index,b.index)
 assert set(a)==set(b)
 print(key,len(a))
 for c in a:
  if c in exact:
   np.testing.assert_array_equal(a[c],b[c]);print(c,'exact')
  else:
   x=a[c].to_numpy(dtype=float);y=b[c].to_numpy(dtype=float)
   np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
   assert [sign(i) for i in x]==[sign(i) for i in y]
   print(c,np.max(abs(x-y)))
print('PASS')
