from run592 import D,P,repo,read,sha,INPUT
from core655 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K658_krug655.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','654e85cbc:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'655.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
from run633 import jump_series
def precheck(save=False):
 assert 'Ran 43 tests' in (D/'TEST655_0.txt').read_text() and '\nOK\n' in (D/'TEST655_0.txt').read_text()
 import run618
 run618.precheck()
 old=pd.read_csv(D/'support618.csv').set_index(['branch','block','h'])
 entries=[];history=[];failure=[];personal=[];prior={}
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y);jump=jump_series(y);dates=np.unique(raw.date.to_numpy(dtype="datetime64[D]"))
  data=axis(raw.loc[raw.date.dt.year<y])
  mem={h:[] for h in H}
  for period in blocks(y)[1:-1]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   xp=run618.signals(data,np.datetime64(period.start_time,'D'),days)[1]
   d,z=check(days,jump,xp[:,:,0])
   assert prior.setdefault(blk,sha(z))==sha(z)
   for hx,h in enumerate(H):
    fit=combine(mem[h],days[0])
    row=records(days,jump,z,h,xp[:,:,hx])
    current=np.bincount(row[2][(row[5][:,2]+row[5][:,3])>0],minlength=17)
    for result in assess(fit,current):
     result['active']=bool(result['active'] and old.loc[(br,blk,h),'second'])
     entries.append(dict(branch=br,block=blk,h=h,**result))
    mem[h].append(row)
 tab=pd.DataFrame(entries)
 if save:
  write('support',entries);write('input',INPUT)
 assert (D/'support655.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT655_0.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE655.txt'],cwd=D).decode().splitlines())
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 params=[];counts=[];feat=[];opened=[];freeze=[];cal=[];graphs=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   allaxes=axis(raw);jump=jump_series(2016 if br=="full" else 2018)
   mem={h:[] for h in H};last=br
  F={}
  if save:print('block',br,blk,flush=True)
  d,z=(check if save else states)(days,jump,parent[1][:,:,1])
  if save:
   for dt,dd,x in zip(days,d,z):opened.append(dict(**meta,s=str(dt),d=str(dd),**dict(zip(NAMES,x))))
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   fit=combine(mem[h],days[0])
   info,_,nodes,root,don,own,lastv=fit
   X,F[h],cl=issue(path,z,fit)
   assert duplicate.setdefault((blk,h),sha(X))==sha(X)
   feat.append(dict(**key,days=len(days),sha256=sha(X)))
   if features:yield X
   if save:
    for n in (1,len(days)):
     a,b,_=issue(path[:n],z[:n],fit)
     np.testing.assert_array_equal(a,X[:n])
     np.testing.assert_array_equal(b,F[h][:n])
    for i,name in enumerate(NAMES):
     for k in range(-1,4):
      data={prefix+col:x for prefix,val in [('local',own[i,k]),('donor',don[i,k])] for col,x in zip('NKTU',val)}
      data.update({prefix+col:x for prefix,val in [('root',root[i])]+[(mode,nodes[mode][i,k]) for mode in 'RGUE'] for col,x in zip('pac',val)})
      params.append(dict(**key,ticker=name,state=k,last=lastv,**info,**data))
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j<5 or not save:continue
    diff=abs(f-path[:,:,1])>1.e-14+1.e-10*abs(path[:,:,1])
    for i,name in enumerate(NAMES):
     counts.append(dict(**key,rule=r,ticker=name,different=diff[:,i].sum(),capped=cl[i,j-5]))
   if save:
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze655.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append(records(days,jump,z,h,path[:,:,1]))
   elif save:
    assert info['history']
    _,_,ii,st,_,mom=records(days,jump,z,h,path[:,:,1])
    event=mom[:,1]>0
    for name in 'RG':
     pr,sz,back=nodes[name][ii,st].T
     alert=pr>=.5
     cal.append(dict(**key,model=name,n=len(ii),positive=event.sum(),alerts=alert.sum(),false_alert=(alert&~event).sum(),brier=fsum((pr-event)**2)/len(ii),mark=fsum(abs(sz[event]-mom[event,2]))/event.sum() if event.any() else np.nan,background=fsum(abs(back-mom[:,3]))/len(ii)))
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('calibration',cal)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
