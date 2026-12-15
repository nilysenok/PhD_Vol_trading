from core666 import *
assert all(x.endswith('OK') for x in subprocess.check_output(['shasum','-a','256','-c','FREEZE666.txt'],cwd=D).decode().splitlines())
for tag,ids in [('synthetic','design'),('calibration','design seen k'),('coverage','branch block h ticker scope'),('bounds','branch block')]:
 a,b=[pd.read_csv(x,float_precision='round_trip').set_index(ids.split(),verify_integrity=True).sort_index() for x in (D/(tag+'666.csv'),P/'early_666'/(tag+'.csv'))]
 assert set(a)==set(b) and a.index.equals(b.index)
 for name in a:
  x=a[name].values;y=b[name].values
  if x.dtype.kind=='f':
   print(tag,name,'max',abs(x-y).max())
   assert (abs(x-y)<=1.e-11*np.maximum(1.,abs(x))).all()
  else:np.testing.assert_array_equal(x,y)
 print(tag,'PASS',len(a),a.size)
