from audit722 import *
import run618
from run592 import sha
def verdict(ch,table,names):
 controls=RULES[:5]+[ch+y for y in 'TGPXYD' if ch+y!=FAM[ch]]
 success=np.array([table[rule]-table[FAM[ch]]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def generate(save=False):
 frozen('PREFREEZE722.txt')
 assert (D/'AUDIT722_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 prior=load(D/"support722.csv");known={};caps=[];signatures=[];params=[];cells=[]
 panel=load(D/'panel721.csv.gz')
 for meta,days,block,ax,pack,parent in run618.generate(False):
  br,blk=meta.values()
  if blk=='2015Q1':
   s=np.array([],dtype='datetime64[D]');past=np.empty((0,17,len(cols)));xp=np.empty((0,17,3))
  cut=np.datetime64(pd.Period(blk).start_time,'D')
  prev=prior[(prior.branch==br)&(prior.block==blk)].reset_index(drop=True)
  F=np.stack([parent[h][:,:,1] for h in H],axis=2)
  curr=feature(ax,days,F)
  refpanel=panel[(panel.branch==br)&(panel.block==blk)]
  np.testing.assert_equal(refpanel[cols].values,curr.reshape(-1,len(cols)))
  def fit_prefix(prefix,savep):
   V=calendar(s,[t for t,y in prefix],cut)
   entries,enabled=support(meta,V,past,curr)
   pd.testing.assert_frame_equal(pd.DataFrame(entries),prev,check_exact=True)
   mask=~np.isnat(V).any(2)
   r=np.zeros(V.shape)
   for i,(ds,y) in enumerate(prefix):
    good=mask[:,i]
    end=V[good,i]
    assert (end<cut).all()
    idv=ds.searchsorted(end)
    np.testing.assert_equal(ds[idv],end)
    r[good,i]=y[idv]/xp[good,i]
   assert np.isfinite(r).all() and (r>=0).all()
   return estimate(mask,r,past,enabled,meta,savep),mask,r
  model,mask,r=fit_prefix([(t[t<cut],y[t<cut]) for t,y in ax],params)
  matrices=prices(parent,curr,model)
  for j in (0,-1):
   t=days[j];clipped=[(d[d<t],y[d<t]) for d,y in ax]
   alt,mask2,r2=fit_prefix(clipped,[])
   np.testing.assert_equal(mask2,mask);np.testing.assert_equal(r2,r)
   now=shape(F[[j]],centres(clipped,days[[j]]))[1]
   a=prices({h:parent[h][[j]] for h in H},now,alt)
   for h in H:np.testing.assert_equal(matrices[h][[j]],a[h])
  for h in H:
   g=matrices[h];x=g[:,:,1]
   for j,rule in enumerate(RULES):
    f=g[:,:,j];sig=sha(f)
    assert known.setdefault((blk,h,rule),sig)==sig
    if j<5:assert sig==ref.loc[br,blk,h,rule]
    if j>=5:
     if blk=='2015Q1':assert sig==ref.loc[br,blk,h,'XP']
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(f[:,i]-x[:,i])>1.e-14+1.e-10*x[:,i]).sum()),capped=0))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=sig))
   if save:pd.DataFrame(signatures[-23:]).to_csv(D/'freeze722.csv',mode='x' if len(signatures)==23 else 'a',header=len(signatures)==23,index=False)
  s=np.r_[s,days];past=np.concatenate([past,curr]);xp=np.concatenate([xp,F])
  yield meta,days,block,ax,pack,matrices
 assert len(signatures)==1242
 if save:
  write('params',pd.DataFrame(params).rename(columns={'action':'part'}))
  write('counts',caps)
  print('PASS',len(signatures),len(caps),len(params))
if __name__=='__main__':
 for _ in generate(True):pass
