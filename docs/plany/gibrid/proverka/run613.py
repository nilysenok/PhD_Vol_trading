from run592 import D,P,repo,read,sha,INPUT
from core613 import *
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K616_krug613.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','62e68a4de:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'613.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def precheck(save=False):
 assert 'Ran 15 tests' in (D/'TEST613_1.txt').read_text() and '\nOK\n' in (D/'TEST613_1.txt').read_text()
 entries=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  data=axis(raw.loc[raw.date.dt.year<y])
  assert all((y0[d0<np.datetime64("2014-10-01")]>0).sum()>=22 for d0,y0 in data)
  for h in H:
   n=k=0;ok=[]
   for b in blocks(y)[:-1]:
    days=np.unique(raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]'))
    d,r,z,count=support(data,days,h)
    if str(b)!='2014Q4':
     ok.append(n>=22 and z>0)
     entries.append(dict(branch=br,block=str(b),h=h,dates=n,rows=k,positives=z,ready=count,active=ok[-1]))
    n+=d;k+=r
   print('support',br,h,sum(ok),len(ok),flush=True)
   gate(ok)
 tab=pd.DataFrame(entries).to_csv(index=False)
 if save:write('support',entries)
 assert (D/'support613.csv').read_text()==tab
 INPUT.clear()
features613=features
def generate(save=False,features=False):
 precheck()
 duplicate={};limits=[];windows=[];counts=[];params=[];frozen=[];feat=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);prior={h:[] for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame);pack=signals(axes,c,dates)
   _,xp,B,t=pack
   Xs,intervals=features613(axes,dates,pack)
   if save:
    print('block',meta,flush=True)
    for j in (0,-1):
     prefix=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
     dt=dates[dates<=dates[j]]
     part=signals(prefix,c,dt)
     for x,y in zip(pack,part):np.testing.assert_array_equal(x[j],y[-1])
     px,pw=features613(prefix,dt,part)
     np.testing.assert_array_equal(px[-1],Xs[j]);assert pw[-1]==intervals[j]
   F={}
   for m,h in enumerate(H):
    X=Xs[:,:,:,m]
    tag=dict(**meta,h=h);digest=sha(X)
    assert duplicate.setdefault((str(period),h,'features'),digest)==digest
    feat.append(dict(**tag,days=len(X),sha256=digest))
    if save:
     for s,(lo,hi) in zip(dates,intervals):windows.append(dict(**tag,s=str(s),first=lo,last=hi))
    if features:yield X
    if period!=blocks(year)[0]:
     beta=train(prior[h],c,tag,params if save else None)
     F[h]=forecast(X,xp[:,:,m],B,beta)
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((str(period),h,rule),digest)==digest
      frozen.append(dict(**tag,rule=rule,days=len(dates),sha256=digest))
      if save and j>=2:
       err=np.max(abs(np.log(f/xp[:,:,m]).sum(axis=1)))
       assert err<=1.e-10
       limits.append(dict(**tag,rule=rule,deviation=err))
       changed=(abs(f-xp[:,:,m])>1e-14+1e-10*abs(xp[:,:,m])).sum(axis=0)
       active=int(X[:,0,0].sum())*int(params[-1]['dates']>=22)
       for i,name in enumerate(NAMES):counts.append(dict(**tag,ticker=name,rule=rule,active=active,different=changed[i]))
    if period.freqstr.startswith('Q'):
     prior[h].extend(archive(axes,dates,h,X,xp[:,:,m]))
   if F:
    if save:pd.DataFrame(frozen[-60:]).to_csv(D/'freeze613.csv',index=False,header=len(frozen)==60,mode='x' if len(frozen)==60 else 'a')
    if not features:yield meta,dates,block,axes,(*pack,t),F
 assert len(frozen)==1080 and len(feat)==60
 if save:
  for tag,val in [('budget',limits),('features',feat),('windows',windows),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 1080 SHA and 40 physically truncated S01 prefixes')
if __name__=='__main__':list(generate(True))
