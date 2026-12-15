"""K612 own independent freeze and calendar reconstruction."""
from run592 import D,P,repo,read,sha,INPUT
from core609 import *
from core608 import FIELDS
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K612_krug609.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','679d018fd:'+card],cwd=D)
assert 'Ran 37 tests' in (D/'TEST609_0.txt').read_text() and '\nOK\n' in (D/'TEST609_0.txt').read_text()
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'609.csv'+('.gz' if tag in ('inputs','past') else '')),mode='x',index=False)
import pyarrow.parquet as pq
from rvi470_audit import ARCHIVE
import hashlib
INVS=[]
def market(year):
 assert year in (2016,2018)
 end=f'{year}-12-31'
 stop=f'{year+1}-01-01'
 raw=pq.read_table(ARCHIVE,columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',stop)]).to_pandas()
 for col in ('begin','end'):raw[col]=pd.to_datetime(raw[col])
 assert raw.begin.ge('2014-01-01').all() and raw.begin.lt(stop).all()
 pan=grid(raw)
 digest=hashlib.sha256()
 for d in sorted(pan):
  digest.update((str(d)+'|'+'|'.join(float(v).hex() for v in pan[d])+'\n').encode())
 ref=pd.read_csv(P/'rvi470/INVENTORY.csv',nrows=2).set_index('end').loc[end]
 assert digest.hexdigest()==ref.sha256 and len(raw)==ref.raw and len(pan)==ref.full
 INVS.append(dict(year=year,n=len(raw),days=len(pan),sha256=digest.hexdigest()))
 return raw
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]

def generate(save=False):
 duplicate={}
 inputs=[];past=[];profiles=[];lags=[];counts=[];params=[];frozen=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);bars=market(year);prior={h:[] for h in H};memory={h:{} for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame);pan=grid(bars[bars.begin<pd.Timestamp(dates[-1])]);pack=signals(axes,c,dates,pan)
   X,mask,xp,B,t,trio,info,ready=pack
   if save:
    print('block',meta,flush=True)
    for j in (0,-1):
     prefix=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
     partial=signals(prefix,c,dates[[j]],grid(bars[bars.begin<pd.Timestamp(dates[j])].copy()))
     for v0,v1 in zip(pack[:8],partial[:8]):np.testing.assert_array_equal(v0[j],v1[0])
    for j,s in enumerate(dates):
     for i,nm in enumerate(NAMES):
      use=ready[j,i]
      assert np.all(trio[j,i]<s)
      row=dict(zip("deu",map(str,trio[j,i]))) if use else dict.fromkeys("deu",None)
      inputs.append(dict(**meta,day=str(s),ticker=nm,mask=mask[j,i],**row,ready=use,**dict(zip(FIELDS,info[j,i])),**dict(zip(COL,X[j,i]))))
   p={h:profile(memory[h],c) for h in H}
   designs={h:design(pack,p[h][2]) for h in H}
   if save:
    for h in H:
     vs,raw_values,a=p[h]
     for v0 in vs:lags.append(dict(**meta,h=h,v=str(v0)))
     for i,nm in enumerate(NAMES):
      cols=dict.fromkeys(('N','S','J','aN','aS','aJ'),0.)
      if a is not None:cols=dict(zip(cols,np.r_[raw_values[i],a[i]]))
      profiles.append(dict(**meta,h=h,ticker=nm,n=len(vs),ready=a is not None,**cols))
   if period!=blocks(year)[0]:
    F={}
    for m,h in enumerate(H):
     beta=train(prior[h],c,dict(**meta,h=h),params if save else None)
     F[h]=forecast(designs[h],xp[:,:,m],B,beta)
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((meta['block'],h,rule),digest)==digest
      frozen.append(dict(**meta,h=h,rule=rule,days=len(dates),sha256=digest))
      if save and j>=2:
       changed=(abs(f-xp[:,:,m])>1e-14+1e-10*abs(xp[:,:,m])).sum(axis=0)
       for i,name in enumerate(NAMES):counts.append(dict(**meta,h=h,ticker=name,rule=rule,active=int(ready[:,i].sum())*int(p[h][2] is not None),different=changed[i]))
    if save:
     pd.DataFrame(frozen[-69:]).to_csv(D/'freeze609.csv',index=False,header=len(frozen)==69,mode='x' if len(frozen)==69 else 'a')
    yield meta,dates,block,axes,pack,F
   # Only now the finished quarter can supply subsequent training rows.
   if period.freqstr.startswith('Q'):
    for h in H:
     obs,rows=insert(memory[h],prior[h],axes,dates,pack,designs[h],h,p[h][2] is not None)
     if save:
      for v0,dd in obs.items():
       for k,(s0,z) in dd.items():past.append(dict(**meta,h=h,v=str(v0),ticker=NAMES[k],s=str(s0),z=z,active=int(ready[dates.searchsorted(s0),k] and p[h][2] is not None)))
 assert len(frozen)==1242 and len(duplicate)==14*69
 if save:
  import gzip
  text=pd.DataFrame(inputs).to_csv(index=False).encode()
  with gzip.open(D/'inputs608.csv.gz','rb') as f:assert f.read()==text
  print('K611 exact inputs SHA',hashlib.sha256(text).hexdigest())
  for tag,val in [('profiles',profiles),('lags',lags),('past',past),('counts',counts),('params',params),('source',INPUT),('index',INVS)]:write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA and 40 physically truncated S01 and RVI prefixes')
if __name__=='__main__':
 for _ in generate(True):pass
