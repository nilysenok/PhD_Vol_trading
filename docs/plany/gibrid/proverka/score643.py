from run643 import *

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
  for label in 'FPR':
   rule=label+"R"
   other=by[(by.branch==br)&(by.h==h)&(by.axis=='ticker')&(by.rule==rule)]
   diff=17*(xp.set_index('key').dq-other.set_index('key').dq)
   assert len(diff)==17
   names=int((diff>1e-10).sum())
   controls=RULES[:5]+[label+r for r in 'LEGUC']
   ok=(tb['XP']-tb[rule]>1e-10)
   for cand in controls:ok&=tb[cand]-tb[rule]>1e-10
   z=decomp[(decomp.parent=='XP')&(decomp.branch==br)&(decomp.h==h)&(decomp.signal==rule)].set_index('block')
   np.testing.assert_allclose(z.gain.reindex(tb.index),tb['XP']-tb[rule],atol=1e-13)
   wins=int(ok[q].sum());outer=bool(ok[~q].all())
   dec.append(dict(branch=br,h=h,signal=label,wins=wins,outer=outer,names=names,passed=outer and names>=9 and wins>=.75*sum(q)))
terms=[]
def split(meta,dates,raw,axes,pack,F,h):
 y=targets(raw,dates,h)
 iok=y>0
 tp=np.full_like(y,np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(ds,ys) in enumerate(axes):
  idx=ds.searchsorted(dates[iok[:,i]])
  tp[iok[:,i],i]=ds[idx+h]
 for label,par in [(t+'R',p) for t in 'FPR' for p in ['XP']+[t+u for u in 'LEGUC']]:
  f=F[:,:,RULES.index(par)];o=F[:,:,RULES.index(label)]
  a,b,up,bad=gains(y,f,o);mat=a+b
  assert (mat[bad]<=1e-15).all()
  if par=='XP':
   den=iok.sum(0)
   r=np.where(iok,y/f,0.)
   b0=np.where(iok,f/o-1,0.)
   R=r.sum(0)/den;B=b0.sum(0)/den
   level=(1.-R.mean())*B.mean()
   sorting=-np.mean(np.where(iok,(r-R.mean())*(b0-B.mean()),0.).sum(0)/den)
   cost=np.mean((b0-np.log1p(b0)).sum(0)/den)
   between=-np.mean((R-R.mean())*(B-B.mean()))
   within=-np.mean(np.where(iok,(r-R)*(b0-B),0.).sum(0)/den)
   gain=fsum(mat.ravel())
   assert abs(sorting-between-within)<1.e-11 and abs(level+sorting-cost-gain)<1.e-11 and cost>=0
   alpha=iok/(17*den);mass=alpha.sum(1)
   ok=mass>0
   er=(alpha*r).sum(1)[ok]/mass[ok]
   eb=(alpha*b0).sum(1)[ok]/mass[ok]
   within_date=-np.sum(alpha[ok]*(r[ok]-er[:,None])*(b0[ok]-eb[:,None]))
   between_date=-np.sum(mass[ok]*(er-R.mean())*(eb-B.mean()))
   assert abs(sorting-between_date-within_date)<1.e-11
   terms.append(dict(**meta,h=h,signal=label,mean_b=B.mean(),within_date=within_date,between_date=between_date,level=level,sorting=sorting,cost=cost,between=between,within=within,gain=gain))
  best_s=max(fsum(row) for row in mat)
  best_v=max(fsum(mat[tp==date]) for date in np.unique(tp[iok]))
  splits.append(dict(**meta,h=h,signal=label,parent=par,gain=fsum(mat.ravel()),linear=fsum(a.ravel()),logpart=fsum(b.ravel()),
     pos=fsum(mat[mat>0]),neg=fsum(mat[mat<0]),best_s=best_s,best_v=best_v,up=int(up.sum()),false_up=int(bad.sum()),cost=fsum(mat[bad])))
 return y
def decompose(meta,dates,y,h,archive,assign,beta,F):
 ok=y>0
 label=np.zeros((*ok.shape,3),int)
 for i,(ds,n,e,st) in enumerate(archive):
  idx=ds.searchsorted(dates[ok[:,i]])
  assert (ds[idx]==dates[ok[:,i]]).all()
  label[ok[:,i],i]=e[idx+h,:3]
 result=[];w=1./(17*ok.sum(0))
 for j,t in enumerate('FPR'):
  base=F[:,:,RULES.index(t+'C')]
  b=assign[t+'R']
  cur=F[:,:,RULES.index(t+'R')]
  gain=np.where(ok,(y/base-y/cur+np.log(base/cur))*w,0.)
  one=(label[:,:,j]==1)&ok
  a=fsum(gain[one]);other=fsum(gain[~one])
  q=np.where(one,(np.log1p(b)-y/F[:,:,1]/beta[t+'R'][4][:,1]*b)*w,0.)
  conditional=fsum(q.ravel())
  assert abs(a+other-next(r['gain'] for r in reversed(splits) if r['signal']==t+'R' and r['parent']==t+'C'))<1.e-11
  result.append(dict(**meta,h=h,signal=t+'R',event=a,rest=other,conditional=conditional,gain=a+other))
 return result
def run():

 perf=[]
 frozen=load(D/'freeze643.csv')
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
   perf.extend(decompose(meta,dates,y,h,pack[1],pack[2][h],pack[3][h],F[h]))
   score(dict(**meta,h=h),y,F[h],pack[0][4],dates)
 print('B and XP worst vs K595',worst)
 decisions()
 for tag,v in [('ledger',ledger),('groups',groups),('decision',dec),('gains',splits),('decomposition',terms),('effect',perf)]:
  if (D/(tag+'643.csv')).exists():assert (D/(tag+'643.csv')).read_text()==pd.DataFrame(v).to_csv(index=False)
  else:write(tag,v)
 print(pd.DataFrame(dec).to_string(index=False))
 old=load(D/'ledger592.csv')
 data=pd.DataFrame(ledger)
 a=data[data.rule.isin(['B','XP'])].reset_index(drop=True)
 b=old[old.rule.isin(['B','XP'])].reset_index(drop=True)
 pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-11)
 print('PASS 1242 SHA, metrics and K595 controls')
if __name__=='__main__':
 ledger=[];groups=[];dec=[];splits=[]
 run()
