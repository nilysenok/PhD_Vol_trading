from pre706 import *
from audit705 import load
def main():
 frozen('PREFREEZE706.txt')
 key=['branch','block','h','ticker']
 a=load(D/'normalization706.csv').set_index(key,verify_integrity=True).sort_index()
 b=load(P/'early_706/normalization.csv').set_index(key,verify_integrity=True).sort_index()
 assert a.index.equals(b.index) and a.shape==b.shape and len(a)==918 and set(a)==set(b)
 for name in a:
  if name in ['prepared','ready']:
   np.testing.assert_equal(a[name].values,b[name].values)
  else:np.testing.assert_allclose(a[name],b[name],rtol=1.e-9,atol=1.e-9)
  print(name,len(a),abs(a[name]-b[name]).max())
 assert max(a.error.max(),b.error.max())<=1.e-11
 for df in [a,b]:
  z=df[df.ready==1]
  assert abs((z.personal/z.common).groupby(level=[0,1,2]).mean()-1).max()<=1.e-11
 print('PASS')
if __name__=='__main__':main()
