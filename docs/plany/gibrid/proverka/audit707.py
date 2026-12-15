from pre707 import *
subprocess.run(['shasum','-a','256','-c','PREFREEZE707.txt'],cwd=D,check=True)
for label,keys,n in [('annual','branch year ticker',102),('support','branch block h ticker mode',1836),('gate','branch h mode',12)]:
 def load(f):
  x=pd.read_csv(f,dtype={'block':str}).set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(x)==n
  return x
 x=load(D/(label+'707.csv'));y=load(P/('early_707/'+label+'.csv'))
 print(label,n,flush=True)
 assert x.index.equals(y.index) and set(x)==set(y)
 for c in x:
  if not (x[c]==y[c]).all():print(pd.concat([x[c],y[c]],axis=1)[x[c]!=y[c]].head())
  np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
print('PASS')
