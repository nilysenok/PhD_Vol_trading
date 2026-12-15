from run708 import *
subprocess.run(['shasum','-a','256','-c','FREEZE708.txt'],cwd=D,check=True)
for label,keys in [('annual','branch year ticker'),('support','branch block h ticker'),('contrast','branch block h channel ref'),('gate','branch h channel')]:
 def load(f):
  return pd.read_csv(f,dtype={'block':str},float_precision='round_trip').set_index(keys.split(),verify_integrity=True).sort_index()
 x=load(D/(label+'708.csv'));y=load(P/('early_708/'+label+'.csv'))
 print(label,len(x),len(y),flush=True)
 assert x.index.equals(y.index) and set(x)==set(y),(x.index.difference(y.index),y.index.difference(x.index),set(x)^set(y))
 for c in x:
  if c in ['norm','other','cosine','remainder'] or c.endswith(('_sum','_sq')):
   print(c,abs(x[c]-y[c]).max())
   np.testing.assert_allclose(x[c],y[c],atol=1.e-9,rtol=1.e-9,equal_nan=True)
  else:
   if not (x[c]==y[c]).all():print(pd.concat([x[c],y[c]],axis=1)[x[c]!=y[c]].head())
   np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
print('PASS')
