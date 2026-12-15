from run615 import *
param=[pd.read_csv(x,keep_default_na=False,float_precision='round_trip') for x in ('params615.csv','../early_615/params.csv')]
worst=np.zeros(2);nn=0;cons=0.
for branch,year in [('full',2016),('T2019',2018)]:
 raw=read(year);prior={h:[] for h in H};extra={h:[] for h in H}
 for period in blocks(year):
  c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
  frame=raw[raw.date<=pd.Timestamp(end)]
  dates=np.unique(frame[frame.date>=pd.Timestamp(c)].date.to_numpy(dtype='datetime64[D]'))
  axes=axis(frame);pack=signals(axes,c,dates)
  inside=period.freqstr.startswith('Q')
  profiles,_,Q,at=features615(axes,dates,pack,inside)
  for m,h in enumerate(H):
   X=profiles[:,:,:,m]
   if period!=blocks(year)[0]:
    d=assembled(prior[h],extra[h],c)
    s,v,x,y,w,q,u,orig=d
    for j,p in enumerate(param):
     pr=p[(p.branch==branch)&(p.block==str(period))&(p.h==h)]
     assert len(pr)==15 and pr.n.eq(len(y)).all()
     assert min(len(s),len(u))>=22
     for r in pr.itertuples():
      b=np.array([r.b0,r.b1,r.b2,r.b3,r.b4,r.b5])
      grad=22*b+mv(x.T,w*(1-y*np.exp(-mv(x,b))))
      if r.rule!='Y':
       u0=q[:,:,7:] if r.rule.endswith('U') else q[:,:,:7]
       log=u0[:,:,0].ravel()
       D=orig if r.rule.endswith('F') else u0[:,:,1:]
       D=D.reshape(-1,6)
       if r.rule=='S':grad+=mv(D.T,1-np.exp(log-mv(D,b)))/17
       else:
        err=np.exp(log)*(1-mv(D,b))-1
        if r.rule!='Q':
         Z=instruments(orig,r.rule)
         dual=np.linalg.solve(gram(Z,Z)+17*np.eye(3),mv(Z.T,err))
         err=mv(Z,dual)
        grad-=mv(D.T,np.exp(log)*err)/17
      worst[j]=max(worst[j],np.linalg.norm(grad));nn+=1
   if inside:
    extra[h].append((Q[:,:,:,m],at,X[dates.searchsorted(at),:,1:]))
    prior[h].extend(archive(axes,dates,h,X,pack[1][:,:,m]))
print('checked',nn,worst,cons)
assert nn==1620 and max(worst)<1.e-9 and cons<1.e-11
print('PASS')
