from run592 import D,P,repo,read,sha,INPUT
from core610 import *
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K613_krug610.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','865560f4a:'+card],cwd=D)
assert 'Ran 5 tests' in (D/'TEST610_0.txt').read_text() and '\nOK\n' in (D/'TEST610_0.txt').read_text()
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'610.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def generate(save=False,features=False):
 duplicate={};windows=[];counts=[];params=[];frozen=[];feat=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);prior={h:[] for h in H};memory={h:[] for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame);pack=signals(axes,c,dates)
   _,xp,B,t=pack
   if save:
    print('block',meta,flush=True)
    for j in (0,-1):
     prefix=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
     dt=dates[dates<=dates[j]]
     part=signals(prefix,c,dt)
     for x,y in zip(pack,part):np.testing.assert_array_equal(x[j],y[-1])
     for h in H:
      partial=sequence(prefix,dt,part,h,memory[h],str(period))
      main=sequence(axes,dates,pack,h,memory[h],str(period))
      np.testing.assert_array_equal(partial[0][-1],main[0][j]);assert partial[1][-1]==main[1][j]
   F={}
   for m,h in enumerate(H):
    X,intervals,mem,tasks=sequence(axes,dates,pack,h,memory[h],str(period))
    tag=dict(**meta,h=h);digest=sha(X)
    assert duplicate.setdefault((str(period),h,'features'),digest)==digest
    feat.append(dict(**tag,days=len(X),sha256=digest))
    if save:
     for s,(n,lo,hi,num) in zip(dates,intervals):windows.append(dict(**tag,day=str(s),n=n,first=lo,last=hi,blocks=num))
    if features:yield X
    if period!=blocks(year)[0]:
     beta=train(prior[h],c,tag,params if save else None)
     F[h]=forecast(X,xp[:,:,m],B,beta)
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((str(period),h,rule),digest)==digest
      frozen.append(dict(**tag,rule=rule,days=len(dates),sha256=digest))
      if save and j>=2:
       changed=(abs(f-xp[:,:,m])>1e-14+1e-10*abs(xp[:,:,m])).sum(axis=0)
       active=int(X[:,0,0].sum())*int(params[-1]['dates']>=22)
       for i,name in enumerate(NAMES):counts.append(dict(**tag,ticker=name,rule=rule,active=active,different=changed[i]))
    if period.freqstr.startswith('Q'):
     prior[h].extend(tasks);memory[h]=mem
   if F:
    if save:pd.DataFrame(frozen[-60:]).to_csv(D/'freeze610.csv',index=False,header=len(frozen)==60,mode='x' if len(frozen)==60 else 'a')
    if not features:yield meta,dates,block,axes,(*pack,t),F
 assert len(frozen)==1080 and len(feat)==60
 if save:
  for tag,val in [('features',feat),('windows',windows),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 1080 SHA and 40 physically truncated S01 prefixes')
if __name__=='__main__':list(generate(True))
