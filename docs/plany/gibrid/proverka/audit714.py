from run714 import *
seal('FREEZE714.txt')
keys={'annual':'branch year ticker','rows':'branch block kind h ticker channel','support':'branch block h ticker channel','gate':'branch h channel'}
errors=[]
for tag,keys0 in keys.items():
 def view(path):return load(path).set_index(keys0.split(),verify_integrity=True).sort_index()
 a=view(D/(tag+'714.csv'));b=view(P/f'early_714/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),a.index.difference(b.index))
 for k in a:
  if k.split('_')[0] in ('distance','gap','cross','diag','c11','c12','c21','c22','g11','g12','g21','g22'):
   print(k,abs(a[k]-b[k]).max())
   fail=~np.isclose(a[k],b[k],atol=1.e-12,rtol=1.e-12,equal_nan=True)
  else:fail=~(a[k].eq(b[k])|(a[k].isna()&b[k].isna()))
  if fail.any():
   print(tag,k,fail.sum(),pd.concat([a[k],b[k]],axis=1)[fail].head(2));errors.append(k)
 print(tag,len(a),len(a.columns))
assert not errors,errors
print('PASS')
