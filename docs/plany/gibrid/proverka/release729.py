from audit729 import *
parents={k:['XP','L1']+[FAM[y] for y in CH if y!=k] for k in CH}
def verdict(ch,table,names):
 controls=[x for x in RULES if x!=FAM[ch]]
 success=np.array([table[rule]-table[FAM[ch]]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def generate(save=False):
 frozen('PREFREEZE729.txt');frozen('SYNTH729.txt');frozen('ISSUED728.txt')
 assert (D/'AUDIT729_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'freeze728.csv').set_index(['branch','block','h','rule']).sha256
 prior0=load(D/'support729.csv')
 caps=[];signatures=[];params=[];checks=[]
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,blk=meta.values()
  xp,d,ready,V,r,C,state=z
  matrices={}
  for k,h in enumerate(H):
   prev=prior0[(prior0.branch==br)&(prior0.block==blk)&(prior0.h==h)].reset_index(drop=True)
   readings,ok=coverage(meta,days,z,cuts,h)
   assert ok
   pd.testing.assert_frame_equal(pd.DataFrame(readings),prev,check_exact=True)
   f=parent[h][:,:,1]
   l1,g,delta,info,err=estimates(z,h,f)
   assert sha(l1)==ref.loc[br,blk,h,'L1']
   checks.append(dict(**meta,h=h,omega=err))
   for ix,alt in cuts:
    past=estimates(alt,h,f[[ix]])
    for q,u in zip(past[:3],(l1,g,delta)):np.testing.assert_equal(q,u[[ix]])
   lam,S,n,neighbor,mass,div,P0,b,count,active=info
   price=cost(info)
   for j,rule in enumerate(RULES[6:]):
    for i,name in enumerate(NAMES):
     sel=active[:,i,j];a=delta[sel,i,j];Pj=P0[sel,i];bj=b[sel,i,j]
     out=dict(**meta,h=h,rule=rule,ticker=name,n=len(a),lam2=np.mean(lam[sel,i]**2),precision=np.mean(Pj),risk=np.mean(bj**2*Pj*.5),avg=np.mean(abs(a)),peak=max(abs(a)),up=int((a>0).sum()))
     out.update({key:price[sel,i,j,y].mean() for y,key in enumerate(CH)})
     params.append(out)
   mat=np.concatenate((parent[h],l1[:,:,None],g),axis=2)
   assert mat.shape==(len(days),17,9) and np.isfinite(mat).all() and (mat>0).all()
   matrices[h]=mat
   for j,rule in enumerate(RULES):
    value=mat[:,:,j];sig=sha(value)
    if j<6:assert ref.loc[br,blk,h,rule]==sig
    if j>=6:
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(value[:,i]-f[:,i])>1.e-14+1.e-10*f[:,i]).sum())))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=sig))
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(days)] for ds,rv in axes]).T
  sub=raw[(raw.date>=pd.Timestamp(days[0]))&(raw.date<=pd.Timestamp(days[-1]))]
  yield meta,days,sub,axes,(d,None,None,None,t),matrices
 if save:
  assert len(signatures)==486
  for tag,rows in [('omega',checks),('params',params),('counts',caps),('freeze',signatures)]:write(tag,rows)
  print(pd.DataFrame(checks).omega.max())
  print('PASS',len(signatures),len(params),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
