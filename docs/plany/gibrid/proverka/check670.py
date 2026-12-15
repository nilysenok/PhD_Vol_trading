from score670 import *
directory=P/'early_670'
def csv(path):return pd.read_csv(path,dtype=dict(block=str,key=str),float_precision='round_trip')
def compare():
 r=csv(directory/'frozen.csv')
 old=csv(P/'early_669/ledger.csv').set_index(K+['rule'])
 assert len(r)==54
 mx=[]
 with gzip.open(directory/'frozen.bin.gz','rb') as stream:
  for (key,x),ref in zip(frozen(),r.itertuples()):
   assert key==(ref.branch,ref.block,ref.h) and len(x)==ref.days
   own=x[:,:,[6,7,8,3,4,5]]
   other=np.frombuffer(stream.read(own.size*8),dtype='<f8').reshape(own.shape)
   assert sha(other)==ref.sha256 and sha(x[:,:,2])==ref.replace_sha
   assert ref.xp_sha==old.loc[key+('XP',),'sha256']
   for j,rule in enumerate(rules):
    assert sha(other[:,:,j])==old.loc[key+(rule,),'sha256']
   np.testing.assert_allclose(other,own,atol=1.e-14,rtol=1.e-10)
   mx.append(np.abs(other-own).max((0,1)))
  assert stream.read()==b''
 print('162 SHA versus respective K672, 54 XP, masks and blocks PASS',len(mx),np.max(mx,axis=0))
def compare_attr():
 keys=K+['rule','axis','key']
 a=csv(D/'attribution670.csv').set_index(keys).sort_index()
 b=csv(directory/'attribution.csv').set_index(keys).sort_index()
 assert a.index.equals(b.index) and a.index.is_unique and set(a.columns)==set(b.columns)
 for name in a.columns:
  print(name,len(a),(a[name]-b[name]).abs().max())
  if name in ['positive','changed','replace','n']:np.testing.assert_array_equal(a[name],b[name])
  else:np.testing.assert_allclose(a[name],b[name],rtol=1.e-10,atol=1.e-11)
 for col in ['KS','KV','KA','US','UV','UA','lo_all','hi_all','lo_row','hi_row','lo_day','hi_day']:
  for cut in (1.e-10,0):
   np.testing.assert_array_equal(a[col]-a.c>cut,b[col]-b.c>cut)
 print('PASS')
if __name__=='__main__':compare()
