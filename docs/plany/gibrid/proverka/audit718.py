from run718 import *
seal('FREEZE718.txt')
keys={'masks':'branch block kind h ticker','rows':'branch block kind h ticker channel','support':'branch block h ticker channel','gate':'branch h channel'}
errors=[]
for tag,keys0 in keys.items():
 def view(path):return load(path).set_index(keys0.split(),verify_integrity=True).sort_index()
 a=view(D/(tag+'718.csv'));b=view(P/f'early_718/{tag}.csv')
 if tag=='rows':
  a=a.rename(columns={'width':'bound',**{f'x{i}':f'n{i}' for i in range(3)},**{f'x{i}c{j}':f'x{i}j{j}' for i,j in np.ndindex(3,5)}})
 if tag=='masks':a=a.rename(columns={f'f{i}':f'b{i}' for i in range(8)})
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b),a.index.difference(b.index))
 for k in a:
  if k in ('d','e','bound'):
   print(k,abs(a[k]-b[k]).max())
   fail=~np.isclose(a[k],b[k],atol=1.e-12,rtol=0.,equal_nan=True)
  else:fail=~(a[k].eq(b[k])|(a[k].isna()&b[k].isna()))
  if fail.any():
   print(tag,k,fail.sum(),pd.concat([a[k],b[k]],axis=1)[fail].head(2));errors.append(k)
 print(tag,len(a),len(a.columns))
assert not errors,errors
print('PASS')
