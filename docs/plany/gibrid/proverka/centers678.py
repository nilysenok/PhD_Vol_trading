from score678 import *
a=load(P/'early_678/params.csv').set_index(rows+['ticker']).sort_index()
b=load(D/'params678.csv').set_index(rows+['ticker']).sort_index()
count=equal=total=0
for br,y in [('full',2016),('T2019',2018)]:
 raw=read(y);jump=panel(y)[1:];dates=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
 data=axis(raw.loc[raw.date.dt.year<y])
 mem={h:[] for h in H}
 for period in blocks(y)[1:]:
  blk=str(period)
  days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
  X=query(days,jump)[0]
  for h in H:
   for j,s in enumerate('SVA'):
    seq=pool([x[j] for x in mem[h]])
    for k,t in enumerate('RLEGUC'):
     key=(br,blk,h,s+t)
     p=a.loc[key].loc[list(NAMES)];q=b.loc[key].loc[list(NAMES)]
     mu=np.array([sum(v[2][:,k])/len(v[0]) if len(v[0]) else 0. for v in seq])
     exact=np.array([fsum(v[2][:,k])/len(v[0]) if len(v[0]) else 0. for v in seq])
     np.testing.assert_equal(exact,q.center.values)
     total+=17;equal+=sum(mu==p.center.values)
     def changed(z):
      if q.days.iloc[0]<22:return np.zeros(17)
      r=(X[:,:,j*6+k]-z)/q.scale.values*q.theta.values
      return ((1+r!=1)&(X[:,:,18]>0)&q.varying.values.astype(bool)).sum(0)
     np.testing.assert_equal(changed(exact),q.changed.values)
     want=changed(mu)
     count+=sum(want!=p.changed.values)
     for i in np.flatnonzero(p.changed.values!=q.changed.values):
      print(key,NAMES[i],mu[i],p.center.iloc[i],want[i],p.changed.iloc[i],q.changed.iloc[i],flush=True)
   if 'Q' in blk:mem[h].append([pairs_for(data,days,X,j,h) for j in range(3)])
print('entries, equal centers, different counts',total,equal,count)
assert count==0
print('PASS')
