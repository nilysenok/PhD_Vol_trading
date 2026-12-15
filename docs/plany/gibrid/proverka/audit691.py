from pathlib import Path
import pandas as pd
import numpy as np
import sys
D=Path(__file__).resolve().parent
def check(tag,keys):
 def get(f):
  t=pd.read_csv(f,dtype=str,keep_default_na=False).set_index(keys,verify_integrity=True).sort_index()
  return t
 a=get(D/(tag+'691.csv'));b=get(D.parent/'early_691'/(tag+'.csv'))
 pd.testing.assert_index_equal(a.index,b.index)
 assert set(a)==set(b)
 for col in a:
  if col=='active':b[col]=b[col].replace({'0':'False','1':'True'})
  if tag=='support' or col=='n':
   print(tag,col,len(a),sum(a[col]!=b[col]))
   assert a[col].equals(b[col]),(a.loc[a[col]!=b[col],col],b.loc[a[col]!=b[col],col])
  else:
   x,y=[z[col].replace('',np.nan).to_numpy(float) for z in [a,b]]
   np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
   np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9,equal_nan=True)
   np.testing.assert_equal(np.sign(x),np.sign(y))
   print(tag,col,len(a),np.nanmax(abs(x-y)),np.isnan(x).sum())
 print(tag,'PASS',len(a),len(a)*(len(keys)+len(a.columns)))
if __name__=='__main__':
 keys=['branch','block']
 check('support',keys)
 if 'second' in sys.argv:
  check('energy',keys+['segment'])
  check('pairs',keys+['segment','channel','ticker'])
