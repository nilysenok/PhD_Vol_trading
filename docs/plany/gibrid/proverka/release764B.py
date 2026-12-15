from pre764B import *
from core592 import base
def dec(x):return DQ.from_float(float(x))
def generate():
 seal('PREFREEZE764B.txt')
 assert (D/'AUDIT764B_0.txt').read_text().endswith('PASS\n')
 support=load(D/'support764B.csv').set_index(['branch','block','h','signal'])
 assert load(D/'gate764B.csv').passed.all()
 for meta,axes,s,cut,F,sha1,sha2,old,x,y,v,m in stream():
  br,b=meta.values()
  if b=='2015Q1':allrows=[];common=[]
  entry=support.loc[(br,b,1,'x')]
  assert entry['first']==sha1 and entry['second']==sha2
  hot=entry['train']
  assert hot or b=='2015Q1'
  assert sum(support.at[(br,b,h,'x'),'n'] for h in H)==len(allrows)
  assert sum(support.at[(br,b,h,'x'),'mn'] for h in H)==len(common)
  model=train(allrows,common,cut) if hot else train([],[],cut)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  for j,h in enumerate(H):
   tag=dict(**meta,h=h);params=[]
   for signal,(q,coef) in zip(channels,model):
    for i,name in enumerate(NAMES):
     k=17*j+i
     z=[w if isinstance(w,DQ) else w[k] for w in q]+[w[k] for w in coef]
     params.append(dict(**tag,signal=signal,ticker=name,**dict(zip('sigma A B psigma pA pB msigma mA mB J P G H N S M'.split(),map(float,z)))))
   a=predict(model,x,j)
   g=F[:,:,j]
   f=np.concatenate([g,g[:,:,1,None]/(1+a)],axis=2)
   assert np.isfinite(f).all() and (f>0).all() and np.abs(a).max()<=.5
   yield tag,s,f,params,a,t,y[:,:,j],v[:,:,j]
  if 'Q' in b:
   allrows.extend(pack(s,v,m,y,F[:,:,:,1],x,False))
   common.extend(pack(s,v,m,y,F[:,:,:,1],x,True))
def decide(L,G):
 z=load(D/'support764B.csv').query("signal == 'x'").set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in channels:
   flags=[];name=k+'_J'
   controls=['XP']+[k+'_'+q for q in 'PGHNS']
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.loss['XP']-a.loss[k+'_M']>1.e-12 and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int(((tab[controls].min(1)-tab[name]>1.e-12)&(tab.XP-tab[k+'_M']>1.e-12)).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,b,keep,r,w,v,prec):
 action=b[:,:,j-5][keep]
 log=np.log1p(action)
 row=w*(log-action*r)
 gain=fsum(row);age=np.bincount(np.unique(v[keep],return_inverse=True)[1],weights=row)
 flips=int(((gain*(gain-age)<0)&(abs(gain)>1.e-12)&(abs(gain-age)>1.e-12)).sum())
 route=logpart=plus=minus=DQ(0)
 if rules[j].endswith('J'):
  for u,g,s,(r0,n) in zip(action,b[:,:,j-3][keep],b[:,:,j][keep],prec):
   if u==g and u==s:continue
   u,g,s=map(dec,(u,g,s))
   route+=r0*(s-u)/n
   logpart+=((1+u)/(1+s)).ln()/n
   total=(r0*(g-u)+((1+u)/(1+g)).ln())/n
   if total>0:plus+=total
   else:minus+=total
  for diff,z in [(2,plus+minus),(5,route+logpart)]:
   parent=b[:,:,j-5+diff][keep]
   assert abs(float(z)-gain+fsum(w*(np.log1p(parent)-parent*r)))<1.e-13
 return dict(linear=fsum(w*(action*(1-r))),cost=fsum(w*(action-log)),gain=gain,dates=len(age),win=int((age>1.e-12).sum()),flips=flips,route=float(route),logpart=float(logpart),benefit=float(plus),harm=float(minus),cap=int((abs(b[:,:,j-5])==.5).sum()))
def run():
 unique()
 L=[];G=[];A=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,params,b,t,y,v in generate():
  A.extend(params)
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  r=y[eval0]/f[:,:,1][eval0]
  prec=[(dec(y[j,i])/dec(f[j,i,1]),int(17*count[i])) for j,i in zip(*np.where(eval0))]
  w=np.broadcast_to(wt,y.shape)[eval0]
  mask=np.where(eval0[:,:,None],y[:,:,None]/f,1.)
  q=mask-1-np.log(mask)
  for j,rule in enumerate(rules):
   a=f[:,:,j];buf=a.astype('<f8',copy=False).tobytes();sha.update(buf);n+=len(buf)
   err=np.where(eval0,a-y,0.)
   tag=dict(**meta,rule=rule)
   loss=fsum((q[:,:,j]*wt).flat)
   L.append(dict(**tag,loss=loss,mae=(abs(err)*wt).sum(),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=digest(a)))
   if j>=5:
    e=accounting(j,b,eval0,r,w,v,prec)
    assert abs(e['gain']+loss-(q[:,:,1]*wt).sum())<1.e-11
    E.append(dict(**tag,**e))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==1404 and len(A)==2754 and len(E)==1134
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
