from run614 import *
param=[pd.read_csv(x,keep_default_na=False,float_precision='round_trip') for x in ('params614.csv','../early_614/params.csv')]
worst=np.zeros(2);nn=0;cons=0.
for branch,year in [('full',2016),('T2019',2018)]:
 raw=read(year);prior={h:[] for h in H};extra={h:[] for h in H}
 for period in blocks(year):
  c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
  frame=raw[raw.date<=pd.Timestamp(end)]
  dates=np.unique(frame[frame.date>=pd.Timestamp(c)].date.to_numpy(dtype='datetime64[D]'))
  axes=axis(frame);pack=signals(axes,c,dates)
  inside=period.freqstr.startswith('Q')
  profiles,_,Q,at=features614(axes,dates,pack,inside)
  for m,h in enumerate(H):
   X=profiles[:,:,:,m]
   if period!=blocks(year)[0]:
    d=assembled(prior[h],extra[h],c)
    s,v,x,y,w,q,u,orig=d
    for j,p in enumerate(param):
     pr=p[(p.branch==branch)&(p.block==str(period))&(p.h==h)]
     assert len(pr)==16 and pr.n.eq(len(y)).all()
     assert min(len(s),len(u))>=22
     for r in pr.itertuples():
      R,z,wt=rows_for(d,r.rule)
      assert abs(fsum(wt)-(len(s)*(not r.rule.endswith('O'))+len(u)*(r.rule!='Y')))<1.e-10
      b=np.array([r.b0,r.b1,r.b2,r.b3,r.b4,r.b5])
      err=wt*(1-z*np.exp(-np.einsum('ij,j->i',R,b)))
      grad=22*b+np.einsum('ij,i->j',R,err)
      worst[j]=max(worst[j],np.linalg.norm(grad));nn+=1
      if r.rule=='Y' or r.rule.endswith('R'):
       ratio=np.exp(q[:,:,0])*np.exp(np.einsum('tni,i->tn',orig-q[:,:,1:7],b))/np.exp(np.einsum('tni,i->tn',orig,b))
       loss=(ratio-1-np.log(ratio)).mean()
       cons=max(cons,abs(loss-float(r.continuation if j else r.consistency)))
   if inside:
    extra[h].append((Q[:,:,:,m],at,X[dates.searchsorted(at),:,1:]))
    prior[h].extend(archive(axes,dates,h,X,pack[1][:,:,m]))
print('checked',nn,worst,cons)
assert nn==1728 and max(worst)<1.e-9 and cons<1.e-11
print('PASS')
