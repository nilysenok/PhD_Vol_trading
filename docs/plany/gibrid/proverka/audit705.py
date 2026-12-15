from pre705 import *
def load(p):
 return pd.read_csv(p,dtype={'block':str,'flag':str,'rule':str,'signal':str,'parent':str,'key':str},float_precision='round_trip')
def pair(tag,keys,n,real=(),skip=()):
 def table(path):
  data=load(path).set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(data)==n
  return data
 x=table(D/(tag+'705.csv'));y=table(P/('early_705/'+tag+'.csv'))
 print(tag,n,flush=True)
 assert set(x)==set(y),set(x)^set(y)
 pd.testing.assert_index_equal(x.index,y.index)
 for c in x:
  if c in skip:continue
  if c in real:
   print(c,abs(x[c]-y[c]).max())
   np.testing.assert_allclose(x[c],y[c],atol=1.e-9,rtol=1.e-9,equal_nan=True)
  else:
   if not (x[c]==y[c]).all():print(pd.concat([x[c],y[c]],axis=1)[x[c]!=y[c]].head())
   np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
if __name__=='__main__':
 frozen('PREFREEZE705.txt')
 pair('support','branch block h ticker',918)
 pair('gate','branch h',6)
 pair('cells','branch block h ticker flag state',23*load(D/'support705.csv').ready.sum(),['m0','m1','m2'])
 pair('mass','branch block h ticker j',306,['peak','effective'])
 print('PASS')
