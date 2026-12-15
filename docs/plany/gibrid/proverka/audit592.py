from run592 import *
import gzip
A=P/'early_592'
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
  names=int((-17*xp.dq>1e-10).sum())
  for label,pairs in {'L':[('XP','ZP'),('LP','S')],'Z':[('XP','LP'),('ZP','S')],'P':[('XP','XG'),('XP','XI')]}.items():
   ok=np.logical_and.reduce([(tb[b]-tb[a])>1e-10 for a,b in pairs+[('XP','B')]])
   wins=int(ok[q].sum());outer=bool(ok[~q].all())
   dec.append(dict(branch=br,h=h,signal=label,wins=wins,outer=outer,names=names,passed=outer and names>=9 and wins>=.75*sum(q)))
def compare(tag,keys):
 x=load(D/(tag+'592.csv'));y=load(A/(tag+'.csv'))
 if 'sha256' in y:y=y.drop(columns=['sha256'])
 assert list(x)==list(y) and not x.duplicated(keys).any() and not y.duplicated(keys).any()
 x=x.set_index(keys).sort_index();y=y.set_index(keys).sort_index()
 if tag=='groups':
  gap=x.loc[x.index.difference(y.index)]
  print('empty independent-only groups',len(gap))
  assert len(gap)==88 and (gap.n==0).all() and (gap.dq==0).all()
  x=x[x.n>0]
 assert x.index.equals(y.index)
 for col in x.columns:
  if x[col].dtype.kind=='f':
   a,b=x[col].values,y[col].values
   exceed=~np.isclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True)
   print(tag,col,len(a),np.nanmax(abs(a-b)),'exceed',sum(exceed))
  else:exceed=x[col].values!=y[col].values
  for i in np.flatnonzero(exceed):fail.append((tag,col,x.index[i],x[col].iloc[i],y[col].iloc[i]))
 print(tag,len(x),'rows',len(fail),'cumulative errors')
def main():
 frozen=load(D/'freeze592.csv')
 ours=frozen.set_index(rows)
 theirs=load(A/'ledger.csv')
 assert frozen[rows+['days']].equals(theirs[rows+['days']])
 check591=load(P/'early_591/ledger.csv')
 check591=check591[check591.rule=='B'].reset_index(drop=True)
 assert theirs[theirs.rule=="B"].reset_index(drop=True).equals(check591)
 print('B hashes match K594',len(check591))
 k=n=0;worst=0.;peak=0.
 with gzip.open(A/'predictions.gz','rb') as gz:
  for br,block,raw,sub,dates,c in stream():
   out,t,*_=simulate(axis(raw[raw.date<sub.date.max()]),c,dates)
   for h in H:
    meta=dict(branch=br,block=block,h=h)
    F=out[h]
    for j,r in enumerate(('B',)+RULES):
     ours=F[:,:,j]
     assert sha(ours)==frozen.sha256[k]
     other=np.frombuffer(gz.read(ours.size*8),dtype='<f8').reshape(ours.shape)
     assert sha(other)==theirs.sha256[k]
     diff=abs(ours-other);tol=1e-14+1e-10*abs(other)
     worst=max(worst,diff.max());peak=max(peak,(diff/tol).max())
     for a,b in zip(*np.where(~(diff<=tol))):fail.append((br,block,h,r,dates[a],NAMES[b],ours[a,b],other[a,b]))
     k+=1;n+=ours.size
    y=targets(sub,dates,h);score(meta,y,F,t,dates)
  assert not gz.read(1)
 print('prediction',k,n,worst,peak,'errors',len(fail))
 decisions()
 for tag,v in [('ledger',ledger),('groups',groups),('decision',dec)]:
  if (D/(tag+'592.csv')).exists():assert (D/(tag+'592.csv')).read_text()==pd.DataFrame(v).to_csv(index=False)
  else:write(tag,v)
 assert pd.DataFrame(ledger).query("rule=='B'").reset_index(drop=True)[['n','zeros','days']].equals(check591[['n','zeros','days']])
 for tag,keys in [('params',['branch','block','ticker']),('states',['branch','block','ticker','rule','day']),('ledger',rows),('groups',rows+['axis','key']),('decision',['branch','h','signal'])]:compare(tag,keys)
 print(pd.DataFrame(dec).to_string(index=False))
 for row in fail:print('DIFF',row)
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':
 ledger=[];groups=[];dec=[];fail=[]
 main()
