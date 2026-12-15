from audit725 import *
from fixed725 import produce
from run592 import sha
import run618
CH='SVA'
FAM={x:x for x in CH}
RULES=rules
def verdict(ch,table,names):
 controls=RULES[:5]+[ch+'D']+list('NLFGHY')+dict(S=[],V=['S','C'],A=['S','PX'])[ch]
 success=np.array([table[rule]-table[ch]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def generate(save=False):
 frozen('PREFREEZE725.txt');frozen('SYNTH725.txt');frozen('SYNTH725c.txt')
 assert (D/'AUDIT725_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 prior=load(D/'support725.csv');known={};caps=[];signatures=[];params=[]
 for meta,days,block,ax,pack,parent in run618.generate(False):
  br,blk=meta.values()
  parent={h:values[:,:,[run618.RULES.index(r) for r in RULES[:5]]] for h,values in parent.items()}
  if blk=='2015Q1':
   s=np.array([],dtype='datetime64[D]');xp=np.empty((0,17,3))
  for h in H:
   for j,r in enumerate(RULES[:5]):assert sha(parent[h][:,:,j])==ref.loc[br,blk,h,r]
  s=np.r_[s,days];xp=np.concatenate([xp,np.stack([parent[h][:,:,1] for h in H],axis=2)])
  prev=prior[(prior.branch==br)&(prior.block==blk)].reset_index(drop=True)
  cut=np.datetime64('2015-01-01')
  cal=[d[d>=cut] for d,_ in ax];y=[v[d>=cut] for d,v in ax]
  entries,state=support(br,blk,cal,days)
  pd.testing.assert_frame_equal(pd.DataFrame(entries),prev,check_exact=True)
  assert state
  good,raw,stats,mult=produce(cal,days,s,y,xp)
  for j in (0,-1):
   t=days[j];clipped=[d[d<t] for d in cal];obs=[v[d<t] for d,v in zip(cal,y)]
   alt=produce(clipped,days[[j]],s[s<t],obs,xp[s<t])
   for v,u in zip(alt,(good,raw,stats,mult)):np.testing.assert_equal(v,u[[j]])
   for h in H:np.testing.assert_equal(alt[-1]*parent[h][[j],:,1,None],(mult*parent[h][:,:,1,None])[[j]])
  for i,name in enumerate(NAMES):
   a=stats[good[:,i],i]
   assert len(a)==prev.ready[i]
   counts=((raw[:,i]<0)|(raw[:,i]>2)).sum(0)
   params.append(dict(**meta,ticker=name,n=len(a),**dict(zip('m dz dx dm freq'.split(),a.mean(0))),**dict(zip(RULES[5:],counts))))
  matrices={}
  for h in H:
   x=parent[h][:,:,1]
   g=np.concatenate((parent[h],x[:,:,None]*mult),axis=2)
   assert g.shape==(len(days),17,19) and np.isfinite(g).all() and (g>0).all()
   matrices[h]=g
   for j,rule in enumerate(RULES):
    f=g[:,:,j];sig=sha(f)
    assert known.setdefault((blk,h,rule),sig)==sig
    if j<5:assert sig==ref.loc[br,blk,h,rule]
    if j>=5:
     np.testing.assert_equal(f[~good],x[~good])
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(f[:,i]-x[:,i])>1.e-14+1.e-10*x[:,i]).sum())))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=sig))
   if save:pd.DataFrame(signatures[-19:]).to_csv(D/'freeze725.csv',mode='x' if len(signatures)==19 else 'a',header=len(signatures)==19,index=False)
  yield meta,days,block,ax,pack,matrices
 assert len(signatures)==1026
 if save:
  write('params',params);write('counts',caps)
  print('PASS',len(signatures),len(caps),len(params))
if __name__=='__main__':
 for _ in generate(True):pass
