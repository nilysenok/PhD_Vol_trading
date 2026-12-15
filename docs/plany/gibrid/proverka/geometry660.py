from score660 import *
from bars660 import trace
fp=load(D/'features660.csv')
g=load(D/'graph660.csv')
for y in [2016,2018]:
 raw,dates,(X,detail,src)=panel(y)
 for r in fp[fp.block==str(y)].itertuples():
  d=dates[dates.astype('datetime64[Y]').astype(int)+1970==y]
  assert sha(query(d,(dates,(X,detail,src)))[0])==r.sha256
 valid=X[:,:,18]>0
 z=X[valid]
 n,q,b,j,neg,first=detail[valid].T
 err=(z[:,0]+z[:,6]+z[:,4]+z[:,10])-b/q
 assert (abs(err)<1.e-13).all()
 np.testing.assert_array_equal(z[:,3],z[:,9]);np.testing.assert_array_equal(z[:,3],z[:,15])
 np.testing.assert_allclose(z[:,11],z[:,2])
 print(y,len(z),'err',np.max(abs(err)),'positive J',sum(j>0),'control mass',np.mean(z[:,3]),'RMS',np.sqrt(np.mean(z[:,[0,6,12]]**2,axis=0)))
 print('subset',g[g.block==str(y)].ready.agg(['sum','size']))
print('PASS')
