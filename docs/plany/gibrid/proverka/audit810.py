from run810 import *
seal('FREEZE810.txt')
assert (D/'RUN810_0.txt').read_bytes()==(D/'REPLAY810_0.txt').read_bytes()
for tag in ['ray','personal','joint']:
 keys=['branch','block','rule','base']+(['family'] if tag=='joint' else ['h'])+(['ticker'] if tag=='personal' else [])
 def table(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 a=table(D/f'{tag}810.csv');b=table(P/'early_810'/f'{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for k in a:
  if k=='sign':pd.testing.assert_series_equal(a[k],b[k],check_exact=True)
  else:
   x=a[k].values;y=b[k].values
   assert np.isfinite(x).all() and np.isfinite(y).all()
   print(tag,k,len(a),abs(x-y).max())
   assert (abs(x-y)<=1e-11*np.maximum(1,np.minimum(abs(x),abs(y)))).all()
   if k in ['d0','d1','dv','ds','delta']:
    assert np.array_equal(x>1e-12,y>1e-12) and np.array_equal(x< -1e-12,y< -1e-12)
print('PASS')
