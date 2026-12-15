from run592 import D,P,repo,read,sha,INPUT
from core651 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K654_krug651.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','5fc27b25b:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'651.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def precheck(save=False):
 assert 'Ran 35 tests' in (D/'TEST651_0.txt').read_text() and '\nOK\n' in (D/'TEST651_0.txt').read_text()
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
   for hx,h in enumerate(H):
    xp=xpall[:,:,hx]
    X,u,g,(v0,m,A,C,q,ok,sigma,res),flags=check(days,data,h)
    U,dm=setup(X,xp)
    assert prior.setdefault((blk,h),sha(U))==sha(U)
    history.append(dict(branch=br,block=blk,h=h,n=len(v0),q=q,control=ok,activations=flags.sum()))
    valid=pack_rows(days,data,h,U,dm,positive=True)
    for j,t in enumerate('SVA'):
     current=np.bincount(valid[2][valid[4][:,j]],minlength=17)
     s,v,i,r,B=select(mem[h],days[0],j)
     assert not r.any()
     var=variability(i,B)
     vary=var[:,[2,6,5]].all()
     key=dict(branch=br,block=blk,h=h,signal=t,varyX=vary,minV=dm[2].min(),degenerate=((X[:,0,18]>0)&~dm[3][:,j,0]).sum())
     ok=old.loc[(br,blk,h),'second'] and min(current)>0 and vary
     for k,mode in enumerate('RLEGUC'):
      count=np.bincount(i,minlength=17)*var[:,k]
      ds=np.unique(s[var[i,k]])
      key['days'+mode]=len(ds);key['min'+mode]=int(min(count))
      for ii,name in enumerate(NAMES):
       personal.append(dict(branch=br,block=blk,h=h,signal=t,rule=mode,ticker=name,n=(i==ii).sum(),active=count[ii],current=current[ii]))
      ok=ok and len(ds)>=22 and min(count)>0
      if k:
       diff=(abs(B[:,0]-B[:,k])>1.e-12).any()
       key['diff'+mode]=diff
       norm=np.sqrt((B[:,[0,k]]**2).sum(0))
       rho=abs(fsum(B[:,0]*B[:,k]))/norm.prod() if min(norm)>1.e-12 else 1.
       key['cosine'+mode]=rho
       ok=ok and diff and rho<1.-1.e-12
     entries.append(dict(**key,current=min(current),active=bool(ok)))
    mem[h].append(pack_rows(days,data,h,U,dm))
 tab=pd.DataFrame(entries)
 if save:
  write('support',entries);write('personal',personal);write('input',INPUT);write('coverage',history)
 assert (D/'support651.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT651_1.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE651.txt'],cwd=D).decode().splitlines())
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 balances=[];params=[];counts=[];feat=[];opened=[];freeze=[];graphs=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   mem={h:[] for h in H};last=br
  F={}
  if save:print('block',br,blk,flush=True)
  for h in H:
   X,d,maps0,diagnostic,flags=(check if save else query)(days,allaxes,h)
   assert duplicate.setdefault((blk,h),sha(X))==sha(X)
   if save:
    end,m,A,C,q,ok,sigma,res=diagnostic
    for model,W,weights in zip(['full','rank'],[A,C],maps0):
     for i in range(17):
      for j in range(17):
       graphs.append(dict(**meta,h=h,model=model,left=NAMES[i],right=NAMES[j],n=len(end),last=str(end[-1]),q=q,center=m[i],A=W[i,j],memory=weights['memory'][i],external=weights['Ext'][i,j],**{t:weights[t][i,j] for t in ['O','P','T','O1','P2','T2']}))
    for k,dt in enumerate(days):opened.append(dict(**meta,h=h,s=str(dt),d=str(d[k]),ready=X[k,0,18],m=int(flags[k].sum()),above=int(flags[k].dot(2**np.arange(17))),res=res,s0=sigma[0],s1=sigma[1]))
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   xp=path[:,:,1]
   X,dm=setup(X,xp)
   theta,info=train(mem[h],c)
   F[h],b,e,el=issue(path,dm,theta)
   feat.append(dict(**key,days=len(days),sha256=sha(X)))
   if features:yield X
   if save:
    for n in (1,len(days)):
     cut=[(ds[ds<days[n-1]],y[ds<days[n-1]]) for ds,y in allaxes]
     xu,du=setup(query(days[:n],cut,h)[0],xp[:n])
     np.testing.assert_array_equal(xu,X[:n])
     np.testing.assert_array_equal(issue(path[:n],du,theta)[0],F[h][:n])
    f0,w,v,ok=dm[:4]
    for j,ch in enumerate('SVA'):
     for k,dt in enumerate(days):
      row=dict(**key,s=str(dt),channel=ch,v=v[k,0,0],ready=bool(ok[k,j,0]),eta=e[k,j,0])
      for cc,mode in enumerate('RLEGUC'):
       q=b[k,j,cc]
       row['rms'+mode]=rms(q).item()
       row['mean'+mode]=q.mean()
       row['error'+mode]=(xp[k]/(1+q)).sum()/xp[k].sum()-1
      balances.append(row)
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j<5 or not save:continue
    ix='SVA'.index(r[0]);mode='RLC'.index(r[1]) if r[1] in 'RLC' else 0
    q=info[ix*3+mode]
    _,_,ii,_,bb=select(mem[h],c,ix)
    var=variability(ii,bb)
    diff=abs(f-xp)>1.e-14+1.e-10*abs(xp)
    for i,name in enumerate(NAMES):
     counts.append(dict(**key,rule=r,ticker=name,different=diff[:,i].sum()))
     params.append(dict(**key,rule=r,ticker=name,last=q['last'],changed=(f[:,i]!=xp[:,i]).sum(),n=(ii==i).sum(),varying=int(var[i,[2,6,5][mode]]),days=q['days'],theta=q['theta'],kkt=q['kkt']))
   if save:
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze651.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append(pack_rows(days,allaxes,h,X,dm,xp))
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('graph',graphs),('balance',balances)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
