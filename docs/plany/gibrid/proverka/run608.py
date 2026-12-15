"""K611 own independent freeze and calendar reconstruction."""
from run592 import D,P,repo,read,sha,INPUT
from core608 import *
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K611_krug608.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','f3dc94647:'+card],cwd=D)
assert 'Ran 31 tests' in (D/'TEST608_0.txt').read_text() and '\nOK\n' in (D/'TEST608_0.txt').read_text()
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'608.csv'+('.gz' if tag in ('inputs','past') else '')),mode='x',index=False)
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
 inputs=[];past=[];counts=[];params=[];frozen=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);bars=market(year);prior={h:[] for h in H}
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
   if len(prior[1])>0:
    F={}
    for m,h in enumerate(H):
     beta=trained(prior,h,meta,c,params if save else None)
     F[h]=prediction(X,xp[:,:,m],B,beta)
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((meta['block'],h,rule),digest)==digest
      frozen.append(dict(**meta,h=h,rule=rule,days=len(dates),sha256=digest))
      if save and j>=2:
       changed=(abs(f-xp[:,:,m])>1e-14+1e-10*abs(xp[:,:,m])).sum(axis=0)
       for i,name in enumerate(NAMES):counts.append(dict(**meta,h=h,ticker=name,rule=rule,active=int(ready[:,i].sum()),different=changed[i]))
    if save:
     pd.DataFrame(frozen[-69:]).to_csv(D/'freeze608.csv',index=False,header=len(frozen)==69,mode='x' if len(frozen)==69 else 'a')
    yield meta,dates,block,axes,pack,F
   # Only now the finished quarter can supply subsequent training rows.
   if period.freqstr.startswith('Q'):
    for h in H:
     data=archive(axes,dates,pack,h)
     prior[h].append(data)
     if save:
      for nm,(_,z,v,s) in zip(NAMES,data):
       past.extend(dict(**meta,h=h,v=str(a),ticker=nm,s=str(b),z=q) for a,b,q in zip(v,s,z))
 assert len(frozen)==1242 and len(duplicate)==14*69
 if save:
  for tag,val in [('inputs',inputs),('past',past),('counts',counts),('params',params),('source',INPUT),('index',INVS)]:write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA and 40 physically truncated S01 and RVI prefixes')
if __name__=='__main__':
 for _ in generate(True):pass
