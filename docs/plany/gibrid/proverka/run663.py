from run592 import D,P,repo,read,sha,INPUT
from core663 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K666_krug663.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','f592970dc:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'663.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
from bars661 import panel as previous,BARS
cache={}
def panel(y):
 if y not in cache:
  s,days,(_,m,tape)=previous(y)
  ds,vals=assemble(tape,ref=(days,m))
  cache[y]=s,ds,vals,tape
 return cache[y]
def precheck(save=False):
 assert 'Ran 56 tests' in (D/'TEST663_1.txt').read_text() and '\nOK\n' in (D/'TEST663_1.txt').read_text()
 import run618
 run618.precheck()
 old=pd.read_csv(D/'support618.csv').set_index(['branch','block','h'])
 entries=[];history=[];failure=[];personal=[];prior={}
 oldg=pd.read_csv(D/'graph662.csv',dtype={'block':str})
 oldd=pd.read_csv(D/'opened662.csv',dtype={'block':str})
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y);jump=panel(y)[1:];dates=np.unique(raw.date.to_numpy(dtype="datetime64[D]"))
  data=axis(raw.loc[raw.date.dt.year<y])
  mem={h:[] for h in H}
  for period in blocks(y)[1:]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   X,d,stats=check(days,jump)
   g=oldg[(oldg.branch==br)&(oldg.block==blk)]
   time=oldd[(oldd.branch==br)&(oldd.block==blk)]
   np.testing.assert_array_equal(time.s.to_numpy('datetime64[D]'),days)
   np.testing.assert_array_equal(time.d.to_numpy('datetime64[D]'),d)
   np.testing.assert_array_equal(g.s.to_numpy('datetime64[D]'),np.repeat(days,17))
   np.testing.assert_array_equal(g.ticker,np.tile(NAMES,len(days)))
   np.testing.assert_array_equal(g[FIELDS[:5]].values,stats[:,:,:5].reshape(-1,5))
   print('graph662 matched',br,blk,len(g))
   if 'Q' not in blk:continue
   for h in H:
    assert prior.setdefault((blk,h),sha(X))==sha(X)
    history.append(dict(branch=br,block=blk,h=h,n=X[:,:,18].sum()))
    extra=[]
    for j,t in enumerate('SVA'):
     key=dict(branch=br,block=blk,h=h,signal=t)
     current=[len(a[0]) for a in pairs_for(data,days,X,j,h,positive=True)]
     extra.append(pairs_for(data,days,X,j,h))
     ok=old.loc[(br,blk,h),'second'] and min(current)>0
     for k,mode in enumerate('RLEGUC'):
      n,ctr,spread,ds,ids,x,r,w,v=prepare(mem[h],j,k)
      count=n*(spread>1.e-12)
      assert (v<days[0]).all()
      key['days'+mode]=len(ds);key['min'+mode]=int(min(count))
      for i,name in enumerate(NAMES):
       personal.append(dict(branch=br,block=blk,h=h,signal=t,rule=mode,ticker=name,n=n[i],active=count[i],current=current[i]))
      ok=ok and len(ds)>=22 and min(count)>0
      if k:
       diff=any((abs(a[:,0]-a[:,k])>1.e-12).any() for b in mem[h] for s,v,a,r in b[j])
       key['diff'+mode]=diff
       rho=cosine(mem[h],j,k);key["cosine"+mode]=rho
       ok=ok and diff and rho<1.-1.e-12
     entries.append(dict(**key,current=min(current),active=bool(ok)))
    mem[h].append(extra)
 tab=pd.DataFrame(entries)
 if save:
  write('support',entries);write('personal',personal);write('bars',BARS);write('input',INPUT);write('coverage',history)
 assert (D/'support663.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT663_0.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE663.txt'],cwd=D).decode().splitlines())
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 params=[];counts=[];feat=[];opened=[];freeze=[];graphs=[];maps=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   allaxes=axis(raw);jump=panel(2016 if br=="full" else 2018)[1:]
   mem={h:[] for h in H};last=br
  F={}
  if save:print('block',br,blk,flush=True)
  X,d,stats=(check if save else query)(days,jump)
  if save:
   for k,dt in enumerate(days):
    opened.append(dict(**meta,s=str(dt),d=str(d[k])))
    for i,name in enumerate(NAMES):
     attr=dict(zip(FIELDS,stats[k,i]))
     graphs.append(dict(**meta,s=str(dt),ticker=name,**attr))
   for j,r in enumerate(RULES[5:]):
    a=X[:,:,j][X[:,:,18]>0]
    maps.append(dict(**meta,rule=r,rows=len(a),nonzero=np.count_nonzero(a),span=np.ptp(a)))
  for h in H:
   assert duplicate.setdefault((blk,h),sha(X))==sha(X)
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   fit=regress(mem[h],c)
   F[h],cl=forecasts(path,X,fit)
   feat.append(dict(**key,days=len(days),sha256=sha(X)))
   if features:yield X
   if save:
    for n in (1,len(days)):
     f,_=forecasts(path[:n],X[:n],fit)
     np.testing.assert_array_equal(f,F[h][:n])
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j<5 or not save:continue
    ix='SVA'.index(r[0]);act=ready(X,ix)
    expiry=max((str(a[1].max()) if len(a[1]) else '') for b in mem[h] for a in b[ix]) if mem[h] else ''
    expiry_all=max((str(a[1].max()) if len(a[1]) else '') for b in mem[h] for sets in b for a in sets) if mem[h] else ''
    diff=abs(f-path[:,:,1])>1.e-14+1.e-10*abs(path[:,:,1])
    q=fit[r]
    for i,name in enumerate(NAMES):
     counts.append(dict(**key,rule=r,ticker=name,different=diff[:,i].sum()))
     params.append(dict(**key,rule=r,ticker=name,last=expiry,alllast=expiry_all,capped=cl[r][i],ready=act[:,i].sum(),changed=(f[:,i]!=path[:,i,1]).sum(),n=q['n'][i],center=q['mean'][i],varying=int(q['spread'][i]>1.e-12),days=q['days'],scale=q['scale'],theta=q['theta'],kkt=q['err']))
   if save:
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze663.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append([pairs_for(allaxes,days,X,j,h,path[:,:,1]) for j in range(3)])
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('graph',graphs),('variation',maps)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
