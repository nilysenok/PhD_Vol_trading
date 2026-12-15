from pre764B import *
seal('FREEZE764B.txt')
unique()
keys=['branch','block','h','rule']
f=load(D/'ledger764B.csv')
g=load(P/'deep_764/ARCHIVE_A.csv').set_index(keys,verify_integrity=True).sort_index()
assert len(g)==100 and len(f)==1404
assert list(f.rule)==rules*54
b=f.head(104).copy();b=b[b.rule!='XP'].copy()
b.rule=b.rule.str.replace('_','',regex=False)
a=b.set_index(keys,verify_integrity=True).sort_index()
assert a.index.equals(g.index)
print('A reconstruction',len(a),len(g))
for col in a.columns:
 if col in ['loss','rmse','mae']:
  e=abs(a[col]-g[col]);r=e/np.minimum(abs(a[col]),abs(g[col]))
  assert max(e.max(),r.max())<1.e-11
  print(col,e.max(),r.max())
 else:
  assert a[col].equals(g[col])
  print(col,'exact')
print(g.groupby(['block','h']).size())
print(f[(f.branch=='full')&(f.block=='2015Q2')&(f.h==1)&(f.rule.isin(['XP','X_P']))][['rule','sha256','loss']].to_string(index=False))
print('PASS')
