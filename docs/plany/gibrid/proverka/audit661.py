from score661 import *
proj=load(D/'projection661.csv').set_index(['branch','block','h','signal'])
dig=load(D/'features661.csv').set_index(['branch','block','h'])
for br,y in [('full',2016),('T2019',2018)]:
 raw,ds,(x,details,tape)=panel(y)
 for i,(ts,op,close) in enumerate(tape):
  obs=np.flatnonzero(x[:,i,-1])
  start=ts.searchsorted(ds[obs]);assert (start>0).all()
  g=np.sign(op[start]-close[start-1]);a=np.sign(close[start]-op[start]);r=np.sign(close[start]-close[start-1])
  z=x[obs,i]
  for col,sign in [(5,g*a),(11,g*a<0),(15,g),(16,r),(17,g*a<0)]:np.testing.assert_array_equal(z[:,col],sign)
  np.testing.assert_array_equal(z[:,0],z[:,10])
  np.testing.assert_array_equal(z[:,11],z[:,17])
  np.testing.assert_array_equal(z[:,12],z[:,15]*z[:,14])
  np.testing.assert_array_equal(z[:,13],z[:,16]*z[:,14])
  assert not x[x[:,i,18]==0,i].any()
 hist={h:[[] for i in NAMES] for h in H}
 worst=0.
 for b in blocks(y)[1:]:
  days=ds[(ds>=b.start_time.to_datetime64())&(ds<=b.end_time.to_datetime64())]
  loc=ds.searchsorted(days)-1
  X=x[loc];Z=np.concatenate([X,details[loc,:,9:]],axis=2)
  for h in H:
   assert sha(X)==dig.loc[(br,str(b),h)].sha256
   if hist[h][0]:
    all0=[np.concatenate(a) for a in hist[h]]
    pool0=np.concatenate([a-np.array([fsum(u) for u in a.T])/len(a) for a in all0])
    for j,key in enumerate('SVA'):
     p=proj.loc[(br,str(b),h,key)]
     cols=idx(j);q=pool0[:,cols]
     coeff=p[['beta'+str(k) for k in range(len(cols))]].to_numpy(float)
     residual=pool0[:,6*j]-np.einsum('ij,j->i',q,coeff)
     normal=np.array([fsum(v*residual) for v in q.T])
     worst=max(worst,max(abs(normal)))
     assert abs(fsum(residual**2)-p.after)<1e-10
     assert abs(fsum(pool0[:,6*j]**2)-p.before)<1e-10
   if 'Q' in str(b):
    for i,(dates,vals) in enumerate(axis(raw[raw.date.between(b.start_time,b.end_time)])):
     k=days.searchsorted(dates[:-h]);mask=(X[k,i,18]==1)&(vals[h:]>=0)
     hist[h][i].append(Z[k[mask],i])
 print(y,'sup |Zt residual|',worst,flush=True)
 assert worst<1.e-9
print('PASS')
