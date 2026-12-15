from run664 import D,P,pd,np,subprocess
assert all(x.endswith('OK') for x in subprocess.check_output(['shasum','-a','256','-c','FREEZE664.txt'],cwd=D).decode().splitlines())
def csv(filename):
 return pd.read_csv(filename,dtype={'block':str},float_precision='round_trip')
for tag,ids in [('episodes','origin'),('counts',''),('risks','k state'),('bounds','h'),('hazard','k weight'),('support','h'),('summary','h outer')]:
 own=csv(D/(tag+'664.csv'));auth=csv(P/'early_664'/(tag+'.csv'))
 idx=['branch','block','ticker']+ids.split()
 if tag=='summary':
  idx=['branch','h','outer']
  full=csv(D/'support664.csv').groupby(idx,as_index=False)[['wait_ok','live_ok']].sum()
  assert own.set_index(['branch','h']).sort_index()[['wait_ok','live_ok']].equals(full[~full.outer].set_index(['branch','h']).sort_index()[['wait_ok','live_ok']])
  assert np.array_equal(own.outer,full[full.outer][['wait_ok','live_ok']].all(axis=1))
  own=full
 assert set(own)==set(auth)
 a,b=[t.set_index(idx,verify_integrity=True).sort_index() for t in (own,auth)]
 assert a.index.equals(b.index)
 for c in a:
  x=a[c].values;y=b[c].values
  if x.dtype.kind=='f':
   print(tag,c,'NA',np.isnan(x).sum(),'max',np.nanmax(abs(x-y)))
   np.testing.assert_allclose(x,y,atol=1.e-13,rtol=0.)
  else:np.testing.assert_array_equal(x,y)
 print(tag,'PASS',len(a),a.size)
print('PASS')
