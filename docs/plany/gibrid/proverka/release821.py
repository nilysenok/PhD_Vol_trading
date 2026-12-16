from pre821 import *
candidates=['P','M','R']
rules=['B','XP','T0','C_J','L_J',*methods]
def parent(rule):return 'D'
def generate():
 seal('READY821.txt');seal('PREFREEZE821.txt')
 assert (D/'AUDIT821_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate821.csv').passed.all()
 ref=load(D/'support821.csv').fillna('').set_index(keys)
 saved=load(D/'history821.csv').set_index(keys+['ticker'])
 for row,people,meta,axes,s,at,y,v,i,z,rho,u,active,curv,gradient,beta in records():
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  f=pd.DataFrame(people).set_index(keys+['ticker'])
  pd.testing.assert_frame_equal(f,saved.loc[f.index],check_exact=True)
  shift=np.einsum('tij,irj->tir',u,beta)
  assert np.max(abs(shift))<=.5+1e-11
  F=at['L_J'];extra=F[:,:,None]*np.exp(shift)
  assert (extra[:,~active]==F[:,~active,None]).all()
  hist=[]
  for j,rule in enumerate(methods):
   for k,nm in enumerate(NAMES):
    delta=upper=0.
    b=beta[k,j]
    if active[k]:
     sel=i==k
     delta,upper=bound(z[sel],rho[sel],curv[k],gradient[k],b,rule)
    hist.append(dict(**meta,rule=rule,ticker=nm,delta=delta,bound=upper,norm=sum(abs(b)),change=sum(abs(shift[:,k,j])>1e-12)))
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([np.stack([at[k] for k in rules[:5]],axis=2),extra],2),shift,hist,t,y,v
def decide(L,G):
 z=load(D/'support821.csv').set_index(keys)
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in candidates:
   flags=[];controls=rules[1:7]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and all(a.rmse[name]<=a.rmse[r] and a.mae[name]<=a.mae[r] for r in ['XP','L_J'])))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,q,y,v,wt,f,bet):
 ev=y>0;wp=np.broadcast_to(wt,y.shape)[ev];b=bet[:,:,j-5][ev]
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
   if j>=5:E.append(dict(**meta,rule=rule,**accounting(j,q,y,v,wt,f,bet)))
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

 assert len(L)==540 and len(E)==270 and len(A)==4590
 for tag,rec in [('ledger',L),('effects',E),('fit',A),('groups',G),('days',days),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
