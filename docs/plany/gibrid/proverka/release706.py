from audit706 import *
import release705
from run592 import sha
def generate(save=False):
 frozen('PREFREEZE706.txt')
 assert (D/'AUDIT706_0.txt').read_text().endswith('PASS\n')
 frozen('ISSUED705.txt')
 ref=load(D/'freeze705.csv').set_index(['branch','block','h','rule']).sha256
 norms=load(D/'normalization706.csv')
 known={};caps=[];signatures=[]
 for meta,days,block,axes,pack,parent in release705.generate(False):
  br,blk=meta.values()
  c=norms[(norms.branch==br)&(norms.block==blk)]
  prices=np.stack([parent[h][:,:,1] for h in k.H],axis=2)
  flags=k.observe(axes,days,prices)[2]
  matrices={};den={}
  for m,h in enumerate(H):
   x=prices[:,:,m]
   settings=c[c.h==h].to_dict('records')
   F,den[h]=transform(parent[h],flags[:,:,m],settings)
   for j in (0,-1):
    cut=[(d[d<days[j]],y[d<days[j]]) for d,y in axes]
    act=k.observe(cut,[days[j]],prices[[j]])[2][:,:,m]
    np.testing.assert_equal(transform(parent[h][[j]],act,settings)[0],F[[j]])
   matrices[h]=F
   for j,rule in enumerate(RULES):
    g=F[:,:,j];digest=sha(g)
    assert known.setdefault((blk,h,rule),digest)==digest
    if j<27:assert digest==ref.loc[br,blk,h,rule]
    if j>=5:
     if blk=='2015Q1':assert digest==ref.loc[br,blk,h,'XP']
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(g[:,i]-x[:,i])>1.e-14+1.e-10*x[:,i]).sum()),capped=0))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=digest))
   if save:pd.DataFrame(signatures[-53:]).to_csv(D/'freeze706.csv',mode='x' if len(signatures)==53 else 'a',header=len(signatures)==53,index=False)
  yield meta,days,block,axes,(*pack,den),matrices
 assert len(signatures)==2862
 if save:write('counts',caps);print('PASS',len(signatures),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
