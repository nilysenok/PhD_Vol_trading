from run611 import *
param=[pd.read_csv(x,keep_default_na=False,float_precision='round_trip') for x in ('params611.csv','../early_611/params.csv')]
worst=np.zeros(2);nn=0
for branch,year in [('full',2016),('T2019',2018)]:
 raw=read(year);bars=market(year);prior={h:[] for h in H};memory={h:[] for h in H}
 for period in blocks(year):
  c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
  frame=raw[raw.date<=pd.Timestamp(end)]
  dates=np.unique(frame[frame.date>=pd.Timestamp(c)].date.to_numpy(dtype='datetime64[D]'))
  axes=axis(frame);pack=signals(axes,c,dates,grid(bars[bars.begin<pd.Timestamp(dates[-1])]))
  for m,h in enumerate(H):
   X,intervals,mem,tasks=sequence(axes,dates,pack,h,memory[h],str(period))
   if period!=blocks(year)[0]:
    for j,p in enumerate(param):
     pr=p[(p.branch==branch)&(p.block==str(period))&(p.h==h)]
     assert len(pr)==21
     if not prior[h]:
      assert pr.n.eq(0).all() and pr.dates.eq(0).all()
      assert not pr[['b'+str(i) for i in range(4)]].to_numpy().any()
      nn+=21
      continue
     s,v,x,y,peer=map(np.asarray,zip(*prior[h]))
     assert ((s<v)&(v<c)).all()
     days,idx,n=np.unique(s,return_inverse=True,return_counts=True)
     for r in pr.itertuples():
      assert len(days)==r.dates and len(y)==r.n and str(v.max())==r.last
      R=regressors(x,r.rule,peer)
      b=np.array([r.b0,r.b1,r.b2,r.b3])[:R.shape[1]]
      if len(days)>=22:
       z=(1-y*np.exp(-np.einsum('ij,j->i',R,b)))/n[idx]
       g=22*b+np.einsum('ij,i->j',R,z)
       worst[j]=max(worst[j],np.linalg.norm(g))
      else:assert not b.any()
      nn+=1
   if period.freqstr.startswith('Q'):prior[h].extend(tasks);memory[h]=mem
print('checked',nn,worst)
assert nn==2268 and max(worst)<1.e-9
print('PASS')
