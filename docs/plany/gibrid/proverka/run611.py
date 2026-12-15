from run592 import D,P,repo,read,sha,INPUT
from core611 import *
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K614_krug611.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','90492d5d6:'+card],cwd=D)
assert 'Ran 22 tests' in (D/'TEST611_0.txt').read_text() and '\nOK\n' in (D/'TEST611_0.txt').read_text()
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'611.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
from run608 import market,INVS
def generate(save=False,features=False):
 inputs=[];limits=[];duplicate={};windows=[];counts=[];params=[];frozen=[];feat=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);bars=market(year);prior={h:[] for h in H};memory={h:[] for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame);pack=signals(axes,c,dates,grid(bars[bars.begin<pd.Timestamp(dates[-1])]))
   old,mask,xp,B,t,trio,info,use=pack
   if save:
    print('block',meta,flush=True)
    for j,s in enumerate(dates):
     for i,nm in enumerate(NAMES):
      row=dict(zip("deu",map(str,trio[j,i]))) if use[j,i] else dict.fromkeys("deu",None)
      inputs.append(dict(**meta,day=str(s),ticker=nm,mask=mask[j,i],**row,ready=use[j,i],**dict(zip(FIELDS,info[j,i])),**dict(zip(COL,old[j,i]))))
    for j in (0,-1):
     prefix=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
     dt=dates[dates<=dates[j]]
     part=signals(prefix,c,dt,grid(bars[bars.begin<pd.Timestamp(dates[j])]))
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
       err=np.max(abs(np.log(f/xp[:,:,m]).sum(axis=1)))
       if not rule.endswith('G'):assert err<=1.e-10
       limits.append(dict(**tag,rule=rule,maximum=err))
       changed=(abs(f-xp[:,:,m])>1e-14+1e-10*abs(xp[:,:,m])).sum(axis=0)
       active=int(X[:,0,0].sum())*int(params[-1]['dates']>=22)
       for i,name in enumerate(NAMES):counts.append(dict(**tag,ticker=name,rule=rule,active=active,different=changed[i]))
    if period.freqstr.startswith('Q'):
     prior[h].extend(tasks);memory[h]=mem
   if F:
    if save:pd.DataFrame(frozen[-69:]).to_csv(D/'freeze611.csv',index=False,header=len(frozen)==69,mode='x' if len(frozen)==69 else 'a')
    if not features:yield meta,dates,block,axes,pack,F
 assert len(frozen)==1242 and len(feat)==60
 if save:
  import gzip,hashlib
  text=pd.DataFrame(inputs).to_csv(index=False).encode()
  with gzip.open(D/'inputs608.csv.gz','rb') as f:assert f.read()==text
  print('K611 exact inputs SHA',hashlib.sha256(text).hexdigest())
  for tag,val in [('limits',limits),('index',INVS),('features',feat),('windows',windows),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA and 40 physically truncated S01 prefixes')
if __name__=='__main__':list(generate(True))
