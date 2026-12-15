from run592 import D,P,repo,read,sha,INPUT
from core653 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K656_krug653.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','5eab55432:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+('653.csv.gz' if tag in ['graph','params'] else '653.csv')),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def precheck(save=False):
 assert 'Ran 41 tests' in (D/'TEST653_1.txt').read_text() and '\nOK\n' in (D/'TEST653_1.txt').read_text()
 import run618
 run618.precheck()
 old=pd.read_csv(D/'support618.csv').set_index(['branch','block','h'])
 entries=[];history=[];failure=[];personal=[];prior={}
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y);dates=np.unique(raw.date.to_numpy(dtype="datetime64[D]"))
  data=axis(raw.loc[raw.date.dt.year<y])
  mem={h:[] for h in H}
  for period in blocks(y)[1:-1]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   xpall=run618.signals(data,np.datetime64(period.start_time,'D'),days)[1]
   Xh,jj,_=check(days,data,xpall)
   for h in H:
    X=Xh[h]
    assert prior.setdefault((blk,h),sha(X))==sha(X)
    history.append(dict(branch=br,block=blk,h=h,n=(jj>=0).sum(),distinct=len(set(jj[jj>=0]))))
    extra=[]
    for j,t in enumerate('SVA'):
     key=dict(branch=br,block=blk,h=h,signal=t)
     current=[len(a[0]) for a in pairs_for(data,days,X,j,h,positive=True)]
     extra.append(pairs_for(data,days,X,j,h))
     ok=old.loc[(br,blk,h),'second'] and min(current)>0
     key["varyW"]=design(pool([a[j] for a in mem[h]]))[-1].all();ok=ok and key["varyW"]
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
  write('support',entries);write('personal',personal);write('input',INPUT);write('coverage',history)
 assert (D/'support653.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT653_0.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE653A.txt'],cwd=D).decode().splitlines())
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 params=[];counts=[];feat=[];opened=[];freeze=[];graphs=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   mem={h:[] for h in H};last=br
  F={}
  if save:print('block',br,blk,flush=True)
  xpall=np.stack([parent[h][:,:,1] for h in H],axis=2)
  Xh,jj,diag=(check if save else query)(days,allaxes,xpall)
  ix,v,M,A0,kappa,eta,deg,ratio,b,F1,F22,cur,prev=diag
  if save:
   rid=dict(zip(ix,range(len(ix))))
   for k,dt in enumerate(days):
    i=rid.get(k)
    if i is None:opened.append(dict(**meta,s=str(dt),j='',latest='',M=0.,A0=0.,kappa=0.,degenerate=0,eta=0.))
    else:opened.append(dict(**meta,s=str(dt),j=str(days[jj[k]]),latest=str(v[i].max()),M=M[i],A0=A0[i],kappa=kappa[i],degenerate=int(deg[i]),eta=eta[i]))
  for hx,h in enumerate(H):
   X=Xh[h]
   assert duplicate.setdefault((blk,h),sha(X))==sha(X)
   if save:
    for i,k in enumerate(ix):
     for l,name in enumerate(NAMES):
      graphs.append(dict(**meta,h=h,s=str(days[k]),ticker=name,v=str(v[i,l]),q=ratio[i,l],b=b[i,l],F1=F1[i,l],F22=F22[i,l],current=cur[i,l,hx],prior=prev[i,l,hx]))
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   fit=regress(mem[h],c)
   F[h],cl=forecasts(path,X,fit)
   feat.append(dict(**key,days=len(days),sha256=sha(X[:,:,:19])))
   if features:yield X[:,:,:19]
   if save:
    for n in (1,len(days)):
     f,_=forecasts(path[:n],X[:n],fit)
     np.testing.assert_array_equal(f,F[h][:n])
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j<5 or not save:continue
    diff=abs(f-path[:,:,1])>1.e-14+1.e-10*abs(path[:,:,1])
    q=fit[r]
    for i,name in enumerate(NAMES):
     counts.append(dict(**key,rule=r,ticker=name,different=diff[:,i].sum()))
     fields={tag+str(a):u[a] for tag,u in [('center',q['mean'][i]),('scale',q['scale']),('theta',q['theta'])] for a in range(4)}
     params.append(dict(**key,rule=r,ticker=name,last=q['last'],capped=cl[r][i],changed=(f[:,i]!=path[:,i,1]).sum(),n=q['n'][i],days=q['days'],kkt=q['err'],**fields))
   if save:
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze653.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append([pairs_for(allaxes,days,X,j,h,path[:,:,1]) for j in range(3)])
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('graph',graphs)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
