from audit705 import *
import run618
from run592 import sha
def generate(save=False):
 frozen('PREFREEZE705.txt')
 assert (D/'AUDIT705_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 cells=load(D/'cells705.csv')
 known={};caps=[];signatures=[]
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values()
  c=cells[(cells.branch==br)&(cells.block==blk)]
  prices=np.stack([parent[h][:,:,1] for h in H],axis=2)
  flags=observe(axes,days,prices)[2]
  for j in (0,-1):
   cut=[(d[d<days[j]],y[d<days[j]]) for d,y in axes]
   np.testing.assert_equal(flags[j],observe(cut,[days[j]],prices[[j]])[2][0])
  matrices={}
  for m,h in enumerate(H):
   x=prices[:,:,m]
   out=np.empty((len(days),17,22))
   for i,name in enumerate(NAMES):
    params=c[(c.h==h)&(c.ticker==name)]
    bank={(row.flag,row.state):(row.n,row.dates,np.array([row.m0,row.m1,row.m2,0.])) for row in params.itertuples()}
    for _,_,value in bank.values():value[3]=fsum(value[:3])
    assert len(bank)==(0 if blk=='2015Q1' else 23)
    out[:,i,:]=deliver(x[:,i],flags[:,i,m],bank or None)
   F=np.concatenate([parent[h][:,:,[0,1,2,3,5]],out],axis=-1)
   matrices[h]=F
   for j,rule in enumerate(RULES):
    g=F[:,:,j];digest=sha(g)
    assert known.setdefault((blk,h,rule),digest)==digest
    if j<5:assert digest==ref.loc[br,blk,h,rule]
    if j>=5:
     if blk=='2015Q1':assert digest==ref.loc[br,blk,h,'XP']
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(g[:,i]-x[:,i])>1.e-14+1.e-10*x[:,i]).sum()),capped=0))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=digest))
   if save:pd.DataFrame(signatures[-27:]).to_csv(D/'freeze705.csv',mode='x' if len(signatures)==27 else 'a',header=len(signatures)==27,index=False)
  yield meta,days,block,axes,pack,matrices
 assert len(signatures)==1458
 if save:write('counts',caps);print('PASS',len(signatures),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
