from run594 import *
rows=['branch','block','h','rule']
def load(file):
 return pd.read_csv(file,dtype={'block':str,'key':str},float_precision='round_trip')
def targets(sub,dates,h):
 y=np.full((len(dates),len(NAMES)),np.nan)
 for i,n in enumerate(NAMES):
  sel=sub[sub.ticker==n].sort_values('date')
  d=sel.date.to_numpy(dtype='datetime64[D]');obs=sel.rv.to_numpy(float)
  y[dates.searchsorted(d[:-h]),i]=obs[h:]
 return y
def score(meta,y,F,t,dates):
 mask=y>0;count=mask.sum(0)
 assert (count>0).all()
 imp=np.where(mask[:,:,None],y[:,:,None]/F,1.)
 l=imp-1-np.log(imp);err=np.where(mask[:,:,None],F-y[:,:,None],0)
 wt=1/(count*17)
 for j,rule in enumerate(('B',)+RULES):
  w=l[:,:,j]*wt
  r=err[:,:,j]
  key=dict(**meta,rule=rule)
  ledger.append(dict(**key,loss=fsum(w.ravel()),rmse=fsum(np.sqrt((r*r).sum(0)/count))/17,mae=fsum((np.abs(r)*wt).ravel()),n=mask.sum(),zeros=(y==0).sum(),days=len(dates)))
  if 'Q' in key['block']:continue
  contr=w-l[:,:,0]*wt
  axes={'ticker':np.broadcast_to(np.array(NAMES),mask.shape),'month':np.broadcast_to(dates.astype('datetime64[M]').astype(str)[:,None],mask.shape),'t':t}
  for ax,v in axes.items():
   for name in ([-1,0,1] if ax=='t' else np.unique(v)):
    use=v==name
    groups.append(dict(**key,axis=ax,key=str(name),n=int(mask[use].sum()),dq=fsum(contr[use])))
def decisions():
 data=pd.DataFrame(ledger)
 by=pd.DataFrame(groups)
 for (br,h),g in data.groupby(['branch','h']):
  tb=g.pivot(index='block',columns='rule',values='loss')
  q=tb.index.str.contains('Q')
  xp=by[(by.branch==br)&(by.h==h)&(by.axis=='ticker')&(by.rule=='XP')]
  assert len(xp)==17
  for label,controls in {'A':['F','AQ'],'G':['GG','GN'],'C':['CM','CU','CN']}.items():
   other=by[(by.branch==br)&(by.h==h)&(by.axis=='ticker')&(by.rule==label)]
   diff=17*(xp.set_index('key').dq-other.set_index('key').dq)
   assert len(diff)==17
   names=int((diff>1e-10).sum())
   ok=np.logical_and.reduce([(tb[k]-tb[label])>1e-10 for k in ['XP','B']+controls])
   wins=int(ok[q].sum());outer=bool(ok[~q].all())
   dec.append(dict(branch=br,h=h,signal=label,wins=wins,outer=outer,names=names,passed=outer and names>=9 and wins>=.75*sum(q)))
def expand():
 inp=load(D/'params594.csv')
 lags=load(D/'lags594.csv')
 models=load(D/'models594.csv')
 p592=load(D/'params592.csv')
 w=['branch','block','ticker']
 wide=[]
 for key,rec in inp.set_index(w).iterrows():
  data=dict(zip(w,key));lm=lags.set_index(w).loc[[key]];ml=models.set_index(w).loc[[key]].set_index('rule')
  data['start']=p592.set_index(w).loc[key,'start']
  m=lm[lm.k==44].set_index('kind')
  data.update(m=m.loc['all','m'],mg=m.loc['cross','m'])
  for code in ('A','F','C','CM'):data['rank'+code]=int(ml.loc[code,'rank'])
  data.update(eG=rec.target,alphaG=rec.alpha,errG=abs(rec.res),eGG=rec.targetG,alphaGG=rec.alphaG,errGG=abs(rec.resG))
  assert not rec.cold
  for alt in ('C','CM','CU','CN'):
   if not ml.loc[alt,'eligible']:
    assert ml.loc[alt,'q']==ml.loc['XP','q'] and ml.loc[alt,'v']==ml.loc['XP','v']
  for code,entry in ml.iterrows():
   data['q'+code]=entry.q;data['v'+code]=entry.v
   if code in GROUPS and code!='XP':
    data['used'+code]=int(entry.eligible)
    for k in 'qve':
     value=entry[k+'I'] if entry.eligible else ml.loc['XP',k+'I']
     data[k+'I'+code]=0. if np.isnan(value) and code in ('C','CU') and k=='e' else value
  wide.append(data)
 write('wide',wide)
 mom=lags.rename(columns={'q':'Q','v':'Z','e':'E','d':'D','du':'U','dw':'W'})
 mom['C']=mom.U-mom.W;mom['CN']=.5*(mom.da+mom.db)
 mom['grid']=mom.kind.eq('cross').astype(int)
 write('moments',mom.drop(columns=['kind','da','db']))
def score_all():
 frozen=load(D/'freeze594.csv')
 shared=frozen[frozen.rule.isin(['B','XP'])].reset_index(drop=True)
 old=load(D/'freeze592.csv')
 old=old[old.rule.isin(['B','XP'])].reset_index(drop=True)
 print('SHA equal by rule',shared.assign(same=old.sha256==shared.sha256).groupby('rule').same.sum())
 import core592 as prior
 worst=0.
 i=0
 for meta,dates,sub,F,t,bd,cold,cal,digest in generate(False):
  # Regenerate the prior independently from the very same earlier inputs.
  branch,block,raw,sub2,d2,c=next(history)
  assert meta==dict(branch=branch,block=block)
  before=prior.simulate(axis(raw[raw.date<sub.date.max()]),c,dates)[0]
  for h in H:
   for idx,code in [(0,'B'),(-1,'XP')]:
    a=before[h][:,:,idx];b=F[h][:,:,int(idx==-1)]
    assert sha(a)==old[(old.branch==branch)&(old.block==block)&(old.h==h)&(old.rule==code)].sha256.item()
    worst=max(worst,np.max(abs(a-b)))
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-14)
   for j,r in enumerate(('B',)+RULES):
    assert frozen.sha256[i]==sha(F[h][:,:,j])
    i+=1
   score(dict(**meta,h=h),targets(sub,dates,h),F[h],t,dates)
 decisions()
 for tag,v in [('ledger',ledger),('groups',groups),('decision',dec)]:
  if (D/(tag+'594.csv')).exists():assert (D/(tag+'594.csv')).read_text()==pd.DataFrame(v).to_csv(index=False)
  else:write(tag,v)
 print(pd.DataFrame(dec).to_string(index=False))
 old=load(D/'ledger592.csv')
 data=pd.DataFrame(ledger)
 print('prior B XP max abs',worst)
 a=data[data.rule.isin(['B','XP'])].reset_index(drop=True)
 b=old[old.rule.isin(['B','XP'])].reset_index(drop=True)
 pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-11)
 print('independent labels and metrics B/XP within tolerance K595')
 expand()
if __name__=='__main__':
 history=stream();ledger=[];groups=[];dec=[]
 score_all()
