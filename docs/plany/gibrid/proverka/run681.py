from run592 import D,P,repo,read,sha,INPUT
from core681 import *
import subprocess
card='docs/plany/gibrid/kartochki/K684_krug681.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','31976ad0d:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'681.csv'),mode='x',index=False)
def load(tag):
 return pd.read_csv(D/(tag+'681.csv'),dtype={'block':str,'key':str},keep_default_na=False,float_precision='round_trip')
def blocks(y):
 return [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def solve(save=False):
 assert 'Ran 8 tests' in (D/'TEST681_0.txt').read_text() and '\nOK\n' in (D/'TEST681_0.txt').read_text()
 support=[];dates=[];ledger=[];status=[];remember={};geo=[]
 for br,y in (('full',2016),('T2019',2018)):
  raw=read(y)
  a=prior(*panel(raw))
  for block in blocks(y):
   meta=dict(branch=br,block=str(block))
   lo=a.d.searchsorted(block.start_time.to_datetime64())
   hi=a.d.searchsorted(block.end_time.to_datetime64(),'right')
   rows=np.arange(lo,hi);sub=a.d[rows]
   assert lo>=22 and (a.d[rows-1]<sub).all()
   if save:
    print(meta,len(rows),flush=True)
    physical=[]
    for p in (lo,hi-1):
     b=prior(*panel(raw[raw.date<pd.Timestamp(a.d[p])]))
     assert len(b.d)==p
     np.testing.assert_equal(b.X[p],a.X[p])
     np.testing.assert_equal(b.donors[p],a.donors[p])
     physical.append((p,b))
    dates.extend(dict(**meta,s=str(s),d=str(t)) for s,t in zip(sub,a.d[rows-1]))
   for h in H:
    key=dict(**meta,h=h)
    result,info=issue(a,h,lo,rows)
    if save:
     for p,b in physical:
      cut,recs=issue(b,h,lo,np.array([p]))
      np.testing.assert_equal(cut[:,0],result[:,p-lo])
      for x,z in zip(recs,info):
       for field in ('n','first','last','low','high','xmin','xmax','m0','t0'):assert x[field]==z[field]
    v,M,cnt=labels(a,h,rows)
    if save:
     assert (cnt[np.isfinite(M)]>=8).all()
     assert np.array_equal(np.isfinite(M),cnt>=8)
     for i,nm in enumerate(NAMES):
      personal=np.flatnonzero(a.mask[rows,i])
      hand=np.full(len(rows),-1)
      hand[personal[:-h]]=rows[personal[h:]]
      np.testing.assert_equal(v[:,i],hand)
      geo.append(dict(**key,ticker=nm,total=len(rows),calendar=len(personal),possible=int((v[:,i]>=0).sum()),available=int(np.isfinite(M[:,i]).sum()),labelsha=sha(v[:,i]),shaM=sha(M[:,i])))
     for j,s in enumerate('SVA'):
      for z in info:
       if z['signal']!=s:continue
       i=NAMES.index(z['ticker'])
       span=z.pop('xmax')-z.pop('xmin')
       use=z['n']>=22 and min(z['low'],z['high'])>0 and span>1e-12
       z['ready']=z['ready'] if use else 0
       z['deltaF']=z.pop('diffF');z['deltaP']=z.pop('diffP')
       valid=use and min(z['deltaF'],z['deltaP'])>1e-12
       known=int(np.isfinite(M[:,i]).sum())
       support.append(dict(**key,**z,span=span,valid=valid,labels=known,active=valid and known>0))
      status.append(dict(**key,signal=s,active=all(t['active'] for t in support[-17:])))
      digest=sha(result[j])
      assert remember.setdefault((str(block),h,s),digest)==digest
      ledger.append(dict(**key,signal=s,days=len(rows),sha256=digest))
    yield key,sub,result,v,M
 if save:
  assert len(support)==2754 and len(status)==162
  for tag,val in [('input',INPUT),('ledger',ledger),('dates',dates),('support',support),('status',status),('geo',geo)]:write(tag,val)
  t=pd.DataFrame(status)
  print(t.groupby(['branch','signal','h']).active.sum())
  print('ready',t.active.sum(),'of',len(t),'barrier',gate(t))
  print('physical cuts 36 exact, all calendar labels checked')
if __name__=='__main__':
 for _ in solve(True):pass
