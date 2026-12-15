from pre710 import *
def load(p):
 return pd.read_csv(p,dtype={'block':str,'rule':str,'key':str},float_precision='round_trip')
def pair(tag,keys,n):
 def table(path):
  data=load(path).set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(data)==n
  return data
 x=table(D/(tag+'710.csv'));y=table(P/('early_710/'+tag+'.csv'))
 print(tag,n,flush=True)
 assert set(x)==set(y),set(x)^set(y)
 pd.testing.assert_index_equal(x.index,y.index)
 for c in x:
  if c=='weight' or c.startswith('x'):
   print(c,abs(x[c]-y[c]).max())
   np.testing.assert_allclose(x[c],y[c],atol=1.e-9,rtol=1.e-9)
  else:
   if not (x[c]==y[c]).all():print(pd.concat([x[c],y[c]],axis=1)[x[c]!=y[c]].head())
   np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
if __name__=='__main__':
 frozen('PREFREEZE710.txt')
 pair('annual','branch year ticker',102)
 pair('support','branch block h ticker',918)
 pair('gate','branch h',6)
 print('PASS')
