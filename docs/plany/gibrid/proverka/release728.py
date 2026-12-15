from audit728 import *
CH='LMP'
FAM={k:k+'1' for k in CH}
parents={k:['XP','E1','G1','Z0']+([k+'2'] if k!='L' else []) for k in CH}
def verdict(ch,table,names):
 controls=RULES[:5]+['E1','G1','Z0']+dict(L=[],M=['L1'],P=['L1','N1'])[ch]
 success=np.array([table[rule]-table[ch+'1']>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def generate(save=False):
 frozen('PREFREEZE728.txt')
 assert (D/'AUDIT728_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 prior0=load(D/'support728.csv')
 caps=[];signatures=[];params=[];checks=[]
 print('gamma',G,'error',polygamma(1,G)-e)
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,blk=meta.values()
  xp,d,ready,V,r,C,state=z
  matrices={}
  for k,h in enumerate(H):
   assert sha(xp[:,:,k])==ref.at[(br,blk,h),'sha']
   prev=prior0[(prior0.branch==br)&(prior0.block==blk)&(prior0.h==h)].reset_index(drop=True)
   readings,ok=coverage(meta,days,z,h)
   assert ok
   pd.testing.assert_frame_equal(pd.DataFrame(readings),prev,check_exact=True)
   price,logs,post,err=one(z,h)
   checks.append(dict(**meta,h=h,E=err[0],G=err[1]))
   for ix,alt in cuts:
    past=one(alt,h)
    for x,y in zip(past[:3],(price,logs,post)):np.testing.assert_equal(x,y[[ix]])
   active=ready&(V>0)&(abs(C[:,:,k])>1.e-10)
   f=parent[h][:,:,1]
   price[~ready]=np.repeat(f[~ready,None],9,axis=1)
   for i,name in enumerate(NAMES):
    sel=active[:,i];a=logs[sel,i];wt=post[sel,i]
    assert len(a)==prev.active[i]
    out=dict(**meta,h=h,ticker=name,n=len(a),C=C[sel,i,k].mean(),V=V[sel,i].mean(),res=(r[sel,i]-.5*V[sel,i]).mean(),prob=wt.mean(),maxprob=wt.max(),above=int((wt>.5).sum()))
    for ix,key in enumerate(CH):out[key+'mean']=abs(a[:,ix]).mean();out[key+'max']=abs(a[:,ix]).max()
    out['diffM']=abs(a[:,1]-a[:,6]).mean();out['diffP']=abs(a[:,2]-a[:,7]).mean()
    params.append(out)
   g=np.concatenate((parent[h],price),axis=2)
   assert g.shape==(len(days),17,14) and np.isfinite(g).all() and (g>0).all()
   matrices[h]=g
   for j,rule in enumerate(RULES):
    mat=g[:,:,j]
    if j>=5:
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(mat[:,i]-f[:,i])>1.e-14+1.e-10*f[:,i]).sum())))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=sha(mat)))
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(days)] for ds,rv in axes]).T
  sub=raw[(raw.date>=pd.Timestamp(days[0]))&(raw.date<=pd.Timestamp(days[-1]))]
  yield meta,days,sub,axes,(None,None,None,None,t),matrices
 if save:
  assert len(signatures)==756
  for tag,rows in [('quad',checks),('params',params),('counts',caps),('freeze',signatures)]:write(tag,rows)
  print(pd.DataFrame(checks)[['E','G']].max())
  print('PASS',len(signatures),len(params),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
