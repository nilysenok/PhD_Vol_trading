from pre752 import *
A=P/'early_752'
def compare(tag,key,zero=False):
 keys=key.split()
 def table(p):return pd.read_csv(p,dtype={'block':str,'key':str},float_precision='round_trip').set_index(keys,verify_integrity=True).sort_index()
 x=table(D/f'{tag}752.csv');y=table(A/f'{tag}.csv')
 assert set(x)==set(y),(set(x)-set(y),set(y)-set(x))
 assert x.index.equals(y.index),(x.index.difference(y.index),y.index.difference(x.index))
 for k in x:
  if k=='sha256':continue
  if not zero and k in 'theta end both tilt cost equal_cost gain_end gain_both'.split():
   print(k,abs(x[k]-y[k]).max())
   np.testing.assert_allclose(x[k],y[k],rtol=1.e-11,atol=1.e-11,equal_nan=True)
  else:pd.testing.assert_series_equal(x[k],y[k],check_exact=True,check_dtype=False)
 print(tag,len(x),'PASS')
if __name__=='__main__':
 seal('PREFREEZE752.txt')
 compare('support','branch block h base',True)
 compare('gate','branch h base',True)
 compare('cross','branch block h base',True)
 print('PASS')
