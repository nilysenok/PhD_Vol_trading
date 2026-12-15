from auditB694 import *
from coreA694 import issue as two
def issue(xp,t,b):
 y,caps=two(xp,t,b)
 caps=caps.copy()
 archive_matrix=np.asfortranarray(b[0][:,0].reshape(-1,4)).reshape(21,17,3,4)
 assert archive_matrix.strides==(408,24,8,8568)
 u,flags=prior.issue(xp,t,archive_matrix)
 for code in OLD:
  k=CODES.index(code)
  y[:,:,:,k]=u[:,:,:,k]
  caps[:,:,:,k]=flags[:,:,:,k]
 return y,caps
def generate(save=False):
 import run618
 verify_file('PREFREEZE694.txt')
 assert (D/'AUDITB694_0.txt').read_text().endswith('PASS distance\n')
 ref=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 co=load(D/'coeff694.csv')
 hist=load(D/'freeze693.csv').set_index(['branch','block','h','rule']).sha256
 ga=load(D/'gate694.csv')
 su=load(D/'support694.csv')
 records=[];caps=[];known={}
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values()
  c=co[(co.branch==br)&(co.block==blk)]
  b=shapes()
  i,j,k=b
  names={nm:l for l,nm in enumerate(NAMES)}
  for row in c.itertuples():
   i[CODES.index(row.rule),row.part,names[row.ticker],H.index(row.h)]=[row.b0,row.bx,row.bz,row.bu]
  for row in ga[(ga.branch==br)&(ga.block==blk)].itertuples():
   j['RE'.index(row.mode),'SVA'.index(row.channel),H.index(row.h)]=[row.g0,row.g1,row.g2,row.g3]
  for row in su[(su.branch==br)&(su.block==blk)&(su.part==1)].itertuples():
   k['SVA'.index(row.channel),H.index(row.h)]=row.rho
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
    if rule in OLD:assert digest==hist[br,blk,h,OLD[rule]],(br,blk,h,rule)
    if j<5:assert digest==ref.loc[br,blk,h,rule]
    if j>=5:
     if blk=='2015Q1':assert digest==ref.loc[br,blk,h,'XP']
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(value[:,i]-f[:,i,k])>1.e-14+1.e-10*f[:,i,k]).sum()),capped=int(marks[:,i,k,j-5].sum()),changed=int((value[:,i]!=f[:,i,k]).sum())))
    records.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=digest))
   if save:pd.DataFrame(records[-26:]).to_csv(D/'freezeC694.csv',mode='x' if len(records)==26 else 'a',header=len(records)==26,index=False)
  yield meta,days,block,axes,(pack,),out
 assert len(records)==1404
 assert pd.DataFrame(records[:78]).to_csv(index=False).encode()==(D/'initialFreeze694.csv').read_bytes()
 if save:print('PASS 78 original SHA, 162 controls')
 if save:write('counts',caps);print('PASS',len(records),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
