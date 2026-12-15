from run677 import *
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT677_0.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE677.txt'],cwd=D).decode().splitlines())
 assert 'PASS' in (D/'AUDIT677_0.txt').read_text()
 old=pd.read_csv(D/'keys677.csv',dtype={'block':str}).set_index(['branch','block','h'])
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 oldcoef=pd.read_csv(D/'freeze674.csv',dtype={'block':str}).set_index(['branch','block','h','rule'])
 params=[];counts=[];feat=[];opened=[];freeze=[];graphs=[];maps=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   obs=series(raw,np.datetime64(str(2017 if br=='full' else 2019)+'-01-01'))
   available=np.zeros_like(obs.valid)
   for i,pos in enumerate(obs.positions):available[pos,i]=True
   mem={h:[] for h in H};last=br
  F={}
  if save:print('block',br,blk,flush=True)
  idx=obs.d.searchsorted(days)-1
  assert (idx>=0).all() and (obs.d[idx]<days).all()
  xx={}
  for h in H:
   _,_,xx[h],timed=cohort(obs,days,h,parent[h][:,:,1])
  for h in H:assert sha(xx[h])==old.loc[(br,blk,h),'sha256']
  if save:
   for k0,(dt,r) in enumerate(zip(days,idx)):
    opened.append(dict(**meta,s=str(dt),d=str(obs.d[r])))
    for i,name in enumerate(NAMES):
     graphs.append(dict(**meta,s=str(dt),d=str(obs.d[r]),ticker=name,Q=obs.q[r,i] if available[r,i] else -1,N=obs.N[r,i] if obs.i[r,i]>=0 else -1,I=obs.i[r,i],J=obs.j[r,i],ready=int(obs.valid[r,i]),**dict(zip('S V A FS FV FA BS BV BA DS DV DA n mask'.split(),timed[k0,i]))))
  for h in H:
   X=xx[h]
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
    if j>=5 and r[1] in 'LEG':assert digest==sha(F[h][:,:,RULES.index('S'+r[1])])
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j>=5 and r[1] in 'LEG':assert digest==oldcoef.loc[(br,blk,h,r),'sha256']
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
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze677.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append([pairs_for(allaxes,days,X,j,h,path[:,:,1]) for j in range(3)])
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('graph',graphs)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
