from audit719 import *
import run618
from run592 import sha
def verdict(ch,table,names):
 controls=RULES[:5]+[ch+y for y in 'CFTDLJ' if ch+y!=FAM[ch]]
 success=np.array([table[rule]-table[FAM[ch]]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def generate(save=False):
 frozen('PREFREEZE719.txt')
 assert (D/'AUDIT719_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 prior=load(D/"support719.csv");known={};caps=[];signatures=[];params=[];cells=[]
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values()
  if blk=='2015Q1':xp={h:np.empty((0,17)) for h in H}
  cut=np.datetime64(pd.Period(blk).start_time,'D')
  dates=data(axes)
  bank=schedule(axes,dates,cut,days,xp)
  prev=prior[(prior.branch==br)&(prior.block==blk)].reset_index(drop=True)
  pd.testing.assert_frame_equal(pd.DataFrame(count_rows(br,blk,bank)),prev,check_exact=True)
  cropped={}
  for j in (0,-1):
   t=days[j];clipped=[(d[d<t],y[d<t]) for d,y in axes]
   cropped[j]=schedule(clipped,dates,cut,days[[j]],xp)
   for tag,(vals,X,active) in cropped[j].items():
    for a,b in zip(vals,bank[tag][0]):np.testing.assert_equal(a,b)
    np.testing.assert_equal(X,bank[tag][1][[j]])
  matrices={}
  for h in H:
   x=parent[h][:,:,1]
   tag=dict(**meta,h=h)
   origin=parent[h][:,:,[0,1,2,3,5]]
   F=issue(origin,bank,tag,params)
   for j in (0,-1):np.testing.assert_equal(F[[j]],issue(origin[[j]],cropped[j],tag,[]))
   assert (F>0).all() and np.isfinite(F).all()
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
   if save:pd.DataFrame(signatures[-23:]).to_csv(D/'freeze719.csv',mode='x' if len(signatures)==23 else 'a',header=len(signatures)==23,index=False)
   xp[h]=np.concatenate((xp[h],x))
  yield meta,days,block,axes,pack,matrices
 assert len(signatures)==1242
 if save:
  table=pd.DataFrame(params).rename(columns={'x':'state','N':'n','lam':'weight','rx':'mx','fc':'delta','df':'remainder',**{f'pix{i}':f'px{i}' for i in range(5)}})
  write('params',table);write('counts',caps)
  print('PASS',len(signatures),len(caps),len(params))
if __name__=='__main__':
 for _ in generate(True):pass
