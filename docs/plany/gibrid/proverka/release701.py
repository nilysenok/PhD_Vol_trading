from audit701 import *
def generate(save=False):
 import run618
 verify_file('PREFREEZE701.txt')
 assert (D/'AUDIT701_0.txt').read_text().endswith('PASS distance\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 co=load(D/'coeff701.csv')
 hist=verified('freeze').set_index(['branch','block','h','rule']).sha256
 records=[];caps=[];known={}
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values()
  c=co[(co.branch==br)&(co.block==blk)]
  assert list(c.rule.unique())==CODES and list(c.ticker.unique())==list(NAMES) and list(c.h.unique())==list(H)
  b=c[['b0','bx','bz','bu']].to_numpy().reshape(21,17,3,4)
  assert b.strides==(408,24,8,8568)
  f=np.stack([parent[h][:,:,1] for h in H],axis=2)
  t=np.stack([parent[h][:,:,2] for h in H],axis=2)
  p,marks=issue(f,t,b)
  for r in [0,len(days)-1]:
   d=days[:r+1]
   if save:
    raw=run618.read(2016 if br=='full' else 2018)
    ax=axis(raw[raw.date<pd.Timestamp(days[r])])
    part=run618.signals(ax,days[0],d)
    px=run618.features618(ax,d,part,False)[0]
    coeff=load(D/'params618.csv')
    for j,h in enumerate(H):
     beta=coeff.loc[(coeff.branch==br)&(coeff.block==blk)&(coeff.h==h),[f'b{x}' for x in range(6)]].to_numpy()[0]
     tt=part[1][:,:,j]*np.exp(np.einsum('tni,i->tn',px[:,:,1:,j],beta))
     np.testing.assert_equal(tt[-1],t[r,:,j])
    np.testing.assert_equal(part[1][-1],f[r])
   np.testing.assert_equal(issue(f[r:r+1],t[r:r+1],b)[0][0],p[r])
  out={}
  for k,h in enumerate(H):
   out[h]=np.concatenate([parent[h][:,:,[0,1,2,3,5]],p[:,:,k]],axis=-1)
   for j,rule in enumerate(RULES):
    value=out[h][:,:,j];digest=sha(value)
    assert known.setdefault((blk,h,rule),digest)==digest
    if rule in REPLAY:assert digest==hist[br,blk,h,REPLAY[rule]],(br,blk,h,rule)
    if rule in ('VE','AE'):assert digest==known[blk,h,'SE']
    if rule=='VC':assert digest==known[blk,h,'SR']
    if rule=='VR':assert digest==known[blk,h,'SC']
    if j<5:assert digest==ref.loc[br,blk,h,rule]
    if j>=5:
     if blk=='2015Q1':assert digest==ref.loc[br,blk,h,'XP']
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(value[:,i]-f[:,i,k])>1.e-14+1.e-10*f[:,i,k]).sum()),capped=int(marks[:,i,k,j-5].sum()),changed=int((value[:,i]!=f[:,i,k]).sum())))
    records.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=digest))
   if save:pd.DataFrame(records[-26:]).to_csv(D/'freeze701.csv',mode='x' if len(records)==26 else 'a',header=len(records)==26,index=False)
  yield meta,days,block,axes,(pack,),out
 assert len(records)==1404
 if save:write('counts',caps);print('PASS',len(records),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
