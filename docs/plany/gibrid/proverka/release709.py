from audit709 import *
import run618
from run592 import sha
FAM={ch:ch+'R' for ch in 'SVA'}
def verdict(ch,table,names):
 controls=RULES[:5]+[ch+y for y in 'LEGUC']
 success=np.array([table[rule]-table[FAM[ch]]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def generate(save=False):
 frozen('PREFREEZE709.txt')
 assert (D/'AUDIT709_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 known={};caps=[];signatures=[];params=[];cells=[]
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values()
  if blk=='2015Q1':
   dates,calendar,X=features709(2016 if br=='full' else 2018,br)
   xp={h:np.empty((0,17)) for h in H}
  cut=np.datetime64(pd.Period(blk).start_time,'D')
  clipped=[(d[d<cut],y[d<cut]) for d,y in axes]
  v=targets0(dates,calendar,cut)
  j=dates.searchsorted(days)
  assert j[0]==len(v) and np.array_equal(dates[j],days)
  Z=X[j]
  matrices={}
  for m,h in enumerate(H):
   x=parent[h][:,:,1]
   tag=dict(**meta,h=h)
   mem=valid(Z,dates,clipped,cut,X,v[:,:,m],h,xp[h])
   settings=solve(mem,cut,tag,params,cells)
   origin=parent[h][:,:,[0,1,2,3,5]]
   F=predict(origin,Z,settings,True)[1]
   for t in (0,-1):
    np.testing.assert_equal(predict(origin[[t]],Z[[t]],settings)[1],F[[t]])
   np.testing.assert_equal(F[:,:,RULES.index('AE')],F[:,:,RULES.index('SC')])
   matrices[h]=F
   for l,rule in enumerate(RULES):
    g=F[:,:,l];digest=sha(g)
    assert known.setdefault((blk,h,rule),digest)==digest
    if l<5:assert digest==ref.loc[br,blk,h,rule]
    if l>=5:
     if blk=='2015Q1':assert digest==ref.loc[br,blk,h,'XP']
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(g[:,i]-x[:,i])>1.e-14+1.e-10*x[:,i]).sum()),capped=0))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=digest))
   if save:pd.DataFrame(signatures[-23:]).to_csv(D/'freeze709.csv',mode='x' if len(signatures)==23 else 'a',header=len(signatures)==23,index=False)
   xp[h]=np.concatenate((xp[h],x))
  yield meta,days,block,axes,pack,matrices
 assert len(signatures)==1242
 if save:
  for p in params:p['active_days']=p.pop('N')
  for tag,val in [('counts',caps),('params',params),('centers',cells)]:write(tag,val)
  print('PASS',len(signatures),len(caps),len(params),len(cells))
if __name__=='__main__':
 for _ in generate(True):pass
