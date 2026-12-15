from run669 import *
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT669_0.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE669.txt'],cwd=D).decode().splitlines())
 parent_vr=pd.read_csv(D/'freeze668.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 old=pd.read_csv(D/'graph668.csv',dtype={'block':str},float_precision='round_trip')
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 params=[];counts=[];feat=[];opened=[];freeze=[];graphs=[];maps=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   data=fullpath(raw,np.datetime64('2017-01-01' if br=='full' else '2019-01-01'))
   for i in range(17):
    m=data[-1][:,i]
    if save:print('FIRST',br,NAMES[i],m[np.flatnonzero(m[:,0]>=0)[0],5:8])
   mem={h:[] for h in H};last=br
  F={}
  if save:print('block',br,blk,flush=True)
  d,g,N,xx=cutpath(raw,days,data,False)
  if save:
   ref=old[(old.branch==br)&(old.block==blk)]
   np.testing.assert_array_equal(ref.s.values,np.repeat(days.astype(str),17))
   np.testing.assert_array_equal(ref.ticker.values,np.tile(NAMES,len(days)))
   np.testing.assert_array_equal(ref.x.values,g.ravel())
   np.testing.assert_array_equal(ref[['nI','nJ','nI0','nJ0','nI1','nJ1']].values,N.reshape(-1,6))
   for k,dt in enumerate(days):
    opened.append(dict(**meta,s=str(dt),d=str(d[k])))
    for i,name in enumerate(NAMES):
     graphs.append(dict(**meta,s=str(dt),ticker=name,x=g[k,i],ready=int(g[k,i]>=0),**dict(zip(('nI','nJ','nI0','nJ0','nI1','nJ1'),N[k,i])),**dict(zip(EXTRA,data[-1][data[0].searchsorted(d[k]),i]))))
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
    if r in ['SL','VL','AL']:assert digest==parent_vr[br,blk,h,'VR'],(meta,h,r)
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
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze669.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append([pairs_for(allaxes,days,X,j,h,path[:,:,1]) for j in range(3)])
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('graph',graphs)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
