"""Independent K827 release. Freeze this file before reading new losses."""
from pre824 import *
candidates=['Q','X','S']
rules=['B','XP','T0','C_J','L_J','D','R',*candidates]
def parent(rule):return 'R' if rule=='Q' else 'Q'
def generate():
 seal('READY824_CODEX.txt');seal('PREFREEZE824.txt')
 assert load(D/'gate824.csv').passed.all()
 ref=load(D/'support824.csv').fillna('').set_index(keys)
 saved=load(D/'history824.csv').set_index(keys+['ticker'])
 for row,people,details,meta,axes,s,at,y,v,x,active,beta in records():
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  z=pd.DataFrame(people).set_index(keys+['ticker'])
  pd.testing.assert_frame_equal(z,saved.loc[z.index],check_exact=True)
  F=at['L_J']
  extra,sel=forecast(F,x,active,beta)
  shift=np.log(extra/F[:,:,None])
  assert np.all(extra[~sel]==F[~sel,None])
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  counts=[]
  if 'Q' not in meta['block']:
   for j,rule in enumerate(candidates):
    g=extra[:,:,j]
    counts.append(dict(**meta,rule=rule,changed=int((abs(shift[:,:,j])>1e-12).sum()),origins=int((sel.sum(1)>=10).sum()),maxlog=float(abs(shift[:,:,j]).max()),sumshift=float(abs(g.sum(1)/F.sum(1)-1).max())))
  yield meta,s,np.concatenate([np.stack([at[k] for k in rules[:7]],axis=2),extra],2),shift,counts,t,y,v

def decide(L,G):
 z=load(D/'support824.csv').set_index(keys)
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in candidates:
   flags=[];controls=['XP','T0','C_J','L_J','D','R']+(['Q'] if name!='Q' else [])
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and all(a.rmse[name]<=a.rmse[r] and a.mae[name]<=a.mae[r] for r in ['XP','L_J'])))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res

def accounting(j,q,y,v,wt,f,bet):
 ev=y>0;wp=np.broadcast_to(wt,y.shape)[ev];b=bet[:,:,j-7][ev]
 rho=y[ev]/f[:,:,4][ev]
 a=fsum(wp*rho*b);c=-fsum(wp*b);p=fsum(wp*rho*(np.expm1(-b)+b))
 assert p>=0 and abs(a+c-p-fsum(wp*(q[:,:,4][ev]-q[:,:,j][ev])))<1e-11
 return dict(signal=a,offset=c,cost=p)

def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;days=[]
 for meta,s,f,bet,pars,t,y,v in generate():

  A.extend(pars)
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  mask=np.where(eval0[:,:,None],y[:,:,None]/f,1.)
  q=mask-1-np.log(mask)
  assert (f>0).all() and np.isfinite(f).all()
  for j,rule in enumerate(rules):
   a=f[:,:,j];buf=a.astype('<f8',copy=False).tobytes();sha.update(buf);n+=len(buf)
   err=np.where(eval0,a-y,0.)
   tag=dict(**meta,rule=rule)
   loss=fsum((q[:,:,j]*wt).flat)
   L.append(dict(**tag,loss=loss,mae=(abs(err)*wt).sum(),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=hashlib.sha256(buf).hexdigest()))
   if j>=7:E.append(dict(**meta,rule=rule,**accounting(j,q,y,v,wt,f,bet)))
   if 'Q' in meta['block']:continue
   if rule in candidates:
    xp=((q[:,:,4]-q[:,:,j])*wt).sum(1)
    own=((q[:,:,rules.index(parent(rule))]-q[:,:,j])*wt).sum(1)
    score={r['rule']:r['loss'] for r in L[-j-1:]}
    for d,against in [(xp,'L_J'),(own,parent(rule))]:assert abs(fsum(d)+loss-score[against])<1e-11
    days.extend(dict(**meta,rule=rule,date=str(d0),base=a0,own=b0) for d0,a0,b0 in zip(s,xp,own))
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))

 assert len(L)==540 and len(E)==162 and len(A)==18
 for tag,rec in [('ledger',L),('effects',E),('counts',A),('groups',G),('days',days),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
