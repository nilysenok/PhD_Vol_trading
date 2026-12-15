"""K604 independent S01 only, two completed quarters."""
from run592 import D,P,repo,read,sha,INPUT,axis
from core601 import *
import subprocess,pandas as pd
card='docs/plany/gibrid/kartochki/K604_krug601.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','6692581aa:'+card],cwd=D)
assert 'Ran 17 tests' in (D/'TEST601_0.txt').read_text() and '\nOK\n' in (D/'TEST601_0.txt').read_text()
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'601.csv'+('.gz' if tag in ('inputs','dates') else '')),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def generate(save=False):
 duplicate={};frozen=[];counts=[];inputs=[];params=[];support=[];states=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);prior={h:[] for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame);pack=signals(axis(frame[frame.date<pd.Timestamp(dates[-1])]),c,dates)
   if save:
    print('block',meta,flush=True)
    for j in (0,-1):
     prefix=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
     partial=signals(prefix,c,dates[[j]])
     for v0,v1 in zip(pack,partial):np.testing.assert_array_equal(v0[j],v1[0])
    for j,s in enumerate(dates):
     for i,nm in enumerate(NAMES):states.append(dict(**meta,day=str(s),ticker=nm,state=int(pack[0][j,i]),t=pack[-1][j,i]))
   if len(prior[1])>0:
    F={}
    for m,h in enumerate(H):
     hist=prior[h][-2:]
     assert all(x[0][-1]<c for x in hist)
     pq=pd.Period(c.astype(object),freq='Q')
     for k,x in enumerate(reversed(hist)):
      target=pq-k-1
      assert x[1].min()>=np.datetime64(target.start_time,'D') and x[0].max()<=np.datetime64(target.end_time,'D')
     model=fit(hist)
     key=dict(**meta,h=h)
     if save:
      basekey=dict(**key,n0=len(hist[0][0]) if len(hist)==2 else 0,n1=len(hist[-1][0]),active=model is not None)
      if model is not None:
       _,local,glob=model
       basekey.update(glob)
       for i,name in enumerate(NAMES):params.append(dict(**key,ticker=name,**{k:v[i] for k,v in local.items()}))
      support.append(basekey)
     F[h]=issue(pack,model,h)
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((meta['block'],h,rule),digest)==digest
      frozen.append(dict(**key,rule=rule,days=len(dates),sha256=digest))
      if save and j>=2:
       xp=pack[1][:,:,m]
       changed=(abs(f-xp)>1e-14+1e-10*abs(xp)).sum(axis=0)
       for i,name in enumerate(NAMES):counts.append(dict(**key,ticker=name,rule=rule,changed=changed[i]))
    if save:
     pd.DataFrame(frozen[-42:]).to_csv(D/'freeze601.csv',index=False,header=len(frozen)==42,mode='x' if len(frozen)==42 else 'a')
    yield meta,dates,block,axes,pack,F
   if period.freqstr.startswith('Q'):
    for h in H:
     data=joint(axes,dates,pack,h);prior[h].append(data)
     v,s,r,x,z=data
     if save:
      for j,day in enumerate(v):
       for i,name in enumerate(NAMES):
        inputs.append(dict(**meta,h=h,v=str(day),ticker=name,s=str(s[j,i]),r=r[j,i],xp=x[j,i],state=int(z[j,i])))
 assert len(frozen)==756 and len(duplicate)==14*42
 if save:
  for tag,val in [('inputs',inputs),('dates',states),('counts',counts),('params',params),('source',INPUT),('support',support)]:write(tag,val);print(tag,len(val))
  print('PASS 756 SHA and 40 physically truncated S01 prefixes')
if __name__=='__main__':
 for _ in generate(True):pass
