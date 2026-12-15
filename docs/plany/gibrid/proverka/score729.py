from math import fsum
from release729 import *
from core650 import gains

rows=['branch','block','h','rule']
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
 bg=pd.DataFrame(groups)
 for (br,h),q in data.groupby(['branch','h']):
  tb=q.pivot(index='block',columns='rule',values='loss')
  tb=tb.reindex(sorted(tb.index,key=lambda x:'Q' not in x))
  a=bg[(bg.branch==br)&(bg.h==h)&(bg.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  assert len(a)==17
  for label,rule in FAM.items():
   names=int(((a.XP-a[rule])*17>1e-10).sum())
   result=verdict(label,{r:tb[r].to_numpy() for r in RULES},names)
   dec.append(dict(branch=br,h=h,signal=label,**result))
terms=[];dsum=[]
def split(meta,dates,raw,axes,pack,F,h):
 y=targets(raw,dates,h)
 iok=y>0
 tp=np.full_like(y,np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(ds,ys) in enumerate(axes):
  idx=ds.searchsorted(dates[iok[:,i]])
  tp[iok[:,i],i]=ds[idx+h]
 for label,par in [(FAM[ch],parent) for ch in CH for parent in parents[ch]]:
  f=F[:,:,RULES.index(par)];o=F[:,:,RULES.index(label)]
  a,b,up,bad=gains(y,f,o);mat=a+b
  assert (mat[bad]<=1e-15).all()
  for axis,dd in {'XP':[('v',tp)],'L1':[('v',tp),('d',pack[0])]}.get(par,[]):
   valid=iok&(~np.isnat(dd))
   vv=np.unique(dd[valid])
   pieces=np.array([fsum(mat[valid&(dd==date)]) for date in vv])
   s=fsum(pieces)
   dsum.append(dict(**meta,h=h,rule=label,parent=par,axis=axis,n=len(vv),win=int((pieces>0).sum()),best=str(vv[pieces.argmax()]),maximum=pieces.max(),worst=str(vv[pieces.argmin()]),minimum=pieces.min(),without=s-pieces.min(),changes=int((np.sign(s-pieces)!=np.sign(s)).sum())))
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
def run():
 frozen('ISSUED729.txt')
 archive=load(D/'freeze729.csv')
 i=0
 for meta,dates,block,axes,pack,F in generate():
  for h in H:
   for j,r in enumerate(RULES):
    assert archive.sha256[i]==sha(F[h][:,:,j])
    i+=1
   y=split(meta,dates,block,axes,pack,F[h],h)
   score(dict(**meta,h=h),y,F[h],pack[4],dates)
 assert i==486
 decisions()
 tb=pd.DataFrame(ledger).pivot(index=['branch','block','h'],columns='rule',values='loss')
 for x in splits:
  row=tb.loc[x['branch'],x['block'],x['h']]
  assert abs(x['gain']-(row[x['parent']]-row[x['signal']]))<1e-11
 for tag,v in [('dates',dsum),('ledger',ledger),('groups',groups),('decision',dec),('gains',splits),('decomposition',terms)]:write(tag,v)
 print(pd.DataFrame(dec).to_string(index=False))
 print('PASS 486 SHA and metrics')
if __name__=='__main__':
 ledger=[];groups=[];dec=[];splits=[]
 run()
