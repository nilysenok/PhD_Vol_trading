from run596 import *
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
 for j,rule in enumerate(RULES):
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
 decomp=pd.DataFrame(splits)
 for (br,h),g in data.groupby(['branch','h']):
  tb=g.pivot(index='block',columns='rule',values='loss')
  q=tb.index.str.contains('Q')
  xp=by[(by.branch==br)&(by.h==h)&(by.axis=='ticker')&(by.rule=='XP')]
  assert len(xp)==17
  for label in 'PZD':
   rule='R'+label
   other=by[(by.branch==br)&(by.h==h)&(by.axis=='ticker')&(by.rule==rule)]
   diff=17*(xp.set_index('key').dq-other.set_index('key').dq)
   assert len(diff)==17
   names=int((diff>1e-10).sum())
   j1,j0={'P':('RJ','RZ'),'Z':('RJ','RP'),'D':('RK','RJ')}[label]
   controls=['XP','B','RW',rule+'E','Y'+label]+(['RA'] if label=='D' else [])
   ok=(tb[j0]-tb[j1]>1e-10)
   for cand in controls:ok&=tb[cand]-tb[rule]>1e-10
   z=decomp[(decomp.branch==br)&(decomp.h==h)&(decomp.signal==label)].set_index('block')
   ok&=z.revision>1e-10
   np.testing.assert_allclose(z.gain.reindex(tb.index),tb.RW-tb[rule],atol=1e-13)
   wins=int(ok[q].sum());outer=bool(ok[~q].all())
   dec.append(dict(branch=br,h=h,signal=label,wins=wins,outer=outer,names=names,passed=outer and names>=9 and wins>=.75*sum(q)))
def split(meta,dates,raw,axes,pack,F,h):
 y=targets(raw,dates,h)
 iok=y>0
 weights=1/(17*iok.sum(0))
 xp=F[:,:,1]
 rawy,tp,R=labels(axes,dates,xp,pack[-1],h)
 gap=(tp==np.datetime64('2015-01-20'))&(np.arange(17)==3)
 np.testing.assert_array_equal(rawy[~gap],y[~gap])
 actual=y/xp;rb=F[:,:,2]/xp
 for label in 'PZD':
  rm=F[:,:,RULES.index('R'+label)]/xp
  tot,revision,resid,miss=gains(rb,rm,R,actual)
  np.testing.assert_allclose(tot[iok],(revision+resid+miss)[iok],atol=1e-13)
  mat=np.where(iok,tot*weights,0.)
  best_s=max(map(fsum,mat))
  best_v=max(fsum(mat[tp==date]) for date in dates)
  def sum17(m):return fsum((m*weights)[iok])
  splits.append(dict(**meta,h=h,signal=label,gain=sum17(tot),revision=sum17(revision),residual=sum17(resid),missing=sum17(miss),best_s=best_s,best_v=best_v,measured=(iok&np.isfinite(R)).sum()))
 return y
def run():
 frozen=load(D/'freeze596.csv')
 old=load(D/'freeze592.csv')
 xp=old[old.rule.isin(['B','XP'])].reset_index(drop=True)
 f=frozen[frozen.rule.isin(['B','XP'])].reset_index(drop=True)
 assert xp[rows+['days']].equals(f[rows+['days']])
 print('SHA equal to K595',sum(xp.sha256==f.sha256))
 import core592 as prior
 from run592 import stream
 history=stream();i=0;worst=0.
 for meta,dates,block,axes,pack,F in generate():
  branch,blk,raw,sub2,d2,c=next(history)
  assert meta==dict(branch=branch,block=blk)
  before=prior.simulate(axis(raw[raw.date<block.date.max()]),c,dates)[0]
  for h in H:
   for idx,code in [(0,'B'),(-1,'XP')]:
    a=before[h][:,:,idx];b=F[h][:,:,int(idx==-1)]
    assert sha(a)==old[(old.branch==branch)&(old.block==blk)&(old.h==h)&(old.rule==code)].sha256.item()
    worst=max(worst,np.max(abs(a-b)))
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-14)
   for j,r in enumerate(RULES):
    assert frozen.sha256[i]==sha(F[h][:,:,j])
    i+=1
   y=split(meta,dates,block,axes,pack,F[h],h)
   score(dict(**meta,h=h),y,F[h],pack[5],dates)
 print('B and XP worst vs K595',worst)
 decisions()
 for tag,v in [('ledger',ledger),('groups',groups),('decision',dec),('gains',splits)]:
  if (D/(tag+'596.csv')).exists():assert (D/(tag+'596.csv')).read_text()==pd.DataFrame(v).to_csv(index=False)
  else:write(tag,v)
 print(pd.DataFrame(dec).to_string(index=False))
 old=load(D/'ledger592.csv')
 data=pd.DataFrame(ledger)
 a=data[data.rule.isin(['B','XP'])].reset_index(drop=True)
 b=old[old.rule.isin(['B','XP'])].reset_index(drop=True)
 pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-11)
 print('PASS 1188 SHA, metrics and K595 controls')
if __name__=='__main__':
 ledger=[];groups=[];dec=[];splits=[]
 run()
