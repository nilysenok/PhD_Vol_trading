from pre702 import *
import sys
final='final' in sys.argv
assert subprocess.run(['shasum','-a','256','-c','FREEZE702.txt' if final else 'PREFREEZE702.txt'],cwd=D).returncode==0
for tag in (('score','comparison','decision') if final else ('coverage','networks','directions','support')):
 idx=['branch','block']
 if tag=='decision':idx=['branch','h','channel']
 elif tag=='networks':idx+=['i','j']
 elif tag!='coverage':idx+=['h','channel']
 if tag in ('directions','score'):idx+=['k']
 if tag=='directions':idx+=['ticker']
 def get(path):return load(path).set_index(idx,verify_integrity=True).sort_index()
 a,b=get(D/(tag+'702.csv')),get(P/'early_702'/(tag+'.csv'))
 pd.testing.assert_index_equal(a.index,b.index)
 assert set(a)==set(b)
 print(tag,len(a))
 for c in a:
  if tag in ('coverage','decision') or c in ('wins','good'):
   np.testing.assert_array_equal(a[c],b[c]);print(c,'exact')
  else:
   x=a[c].to_numpy(dtype=float);y=b[c].to_numpy(dtype=float)
   np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
   if c in ('own','minimum'):np.testing.assert_equal(x>1e-10,y>1e-10)
   print(c,np.max(abs(x-y)))
print('PASS')
