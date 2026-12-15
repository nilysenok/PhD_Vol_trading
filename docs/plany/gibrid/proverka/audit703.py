from pre703 import *
import sys
def verify(tag,keys,n):
 def load(p):
  x=pd.read_csv(p,float_precision='round_trip').set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(x)==n
  return x
 x=load(D/(tag+'703.csv'));y=load(P/('early_703/'+tag+'.csv'))
 print(tag,n,flush=True)
 assert set(x)==set(y)
 pd.testing.assert_index_equal(x.index,y.index)
 for c in x:
  if c in ['delta','weight','S0','S1']:
   np.testing.assert_allclose(x[c],y[c],atol=1e-9,rtol=1e-9,equal_nan=True)
   print(c,abs(x[c]-y[c]).max())
  else:
   if not (x[c]==y[c]).all():print(pd.concat([x[c],y[c]],axis=1)[x[c]!=y[c]].head())
   np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
if __name__=='__main__':
 frozen('PREFREEZE703.txt')
 verify('coverage','branch year h ticker',306)
 if 'release' in sys.argv:
  frozen('FREEZE703.txt')
  verify('counts','branch year h ticker Z flag value',7344)
  verify('contrasts','branch year h flag target',324)
  verify('triples','branch year ticker',102)
  verify('annual','branch year h',18)
 print('PASS')
