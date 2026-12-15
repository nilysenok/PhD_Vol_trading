from run711 import *
seal('FREEZE711.txt')
keys={'annual':'branch year ticker','rows':'branch block h ticker channel','support':'branch block h ticker channel mode','gate':'branch h channel mode'}
errors=[]
for tag,keys0 in keys.items():
 def view(path):return load(path).set_index(keys0.split(),verify_integrity=True).sort_index()
 a=view(D/(tag+'711.csv'));b=view(P/f'early_711/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for k in a:
  if k in ['lo0','lo1','hi0','hi1','lower','upper']:
   print(k,abs(a[k]-b[k]).max())
   fail=~np.isclose(a[k],b[k],atol=1.e-12,rtol=0,equal_nan=True)
  else:fail=~(a[k].eq(b[k])|(a[k].isna()&b[k].isna()))
  if fail.any():
   print(tag,k,fail.sum(),pd.concat([a[k],b[k]],axis=1)[fail].head(2));errors.append(k)
 print(tag,len(a),len(a.columns))
assert not errors,errors
print('PASS')
