from pre748 import *
from core592 import base
def generate():
 seal('PREFREEZE748.txt')
 assert (D/'AUDIT748_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate748.csv').passed.all()
 for meta,s,cut,F,ref,raw,axes in stream():
  br,b,h=meta.values()
  if b=='2015Q1' and h==1:old={k:Moments() for k in H}
  if h==1:t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  B,XP=F[:,:,0],F[:,:,1];x=(XP-B)/(XP+B)
  bank=old[h]
  assert (ref.days==bank.days).all()
  par=bank.fit(ref.weak.min())
  params=[dict(**meta,rule=k,linear=row[17],quadratic=row[18],**dict(zip(NAMES,row[:17]))) for row,k in zip(par,['C','MZ','MI','VZ','VI','HZ','HI'])]
  u=np.array([issue(a,par) for a in x])
  f=np.concatenate([F,XP[:,:,None]*np.exp(u)],axis=2)
  assert f.shape==(len(s),17,18) and np.isfinite(f).all() and (f>0).all()
  y,v,m=label(raw,s,h)
  yield meta,s,f,params,u,t,y,v,m
  if 'Q' in b:
   assert (v[m]<=s[-1]).all() and (v[m]>np.broadcast_to(s[:,None],m.shape)[m]).all()
   for val,r,mask,day in zip(x,y/XP,m,v):bank.add(val,r,mask,day)
def decide(L,G):
 z=load(D/'support748.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in marks:
   flags=[];name=k+'I'
   for b,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,b,h),'active'] and min(a.loss['XP'],a.loss['C'],*[a.loss[k+c] for c in 'ZSO'])-a.loss[name]>1e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int(((tab[['XP',k+'Z',k+'S']].min(1)-tab[name])>1e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def run():
 L=[];G=[];A0=[];E=[];T=[];sha=hashlib.sha256();n=0
 for meta,s,f,params,u,t,y,v,m in generate():
  A0+=params
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  w=np.broadcast_to(wt,y.shape)[eval0]
  mask=np.where(eval0[:,:,None],y[:,:,None]/f,1.)
  q=mask-1-np.log(mask)
  for j,rule in enumerate(rules):
   a=f[:,:,j];buf=a.astype('<f8',copy=False).tobytes();sha.update(buf);n+=len(buf)
   err=np.where(eval0,a-y,0.)
   tag=dict(**meta,rule=rule)
   loss=(q[:,:,j]*wt).sum()
   L.append(dict(**tag,loss=loss,mae=(abs(err)*wt).sum(),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=digest(a)))
   if j>=5:
    parents=['XP'] if rule=='C' else ['C'] if rule.endswith('Z') else [rule[0]+'Z']
    if rule.endswith('I'):parents.append('XP')
    for parent in parents:
     k=rules.index(parent)
     b=u[:,:,j-5]-(u[:,:,k-5] if k>=5 else 0.)
     e=effect(b[eval0],mask[:,:,k][eval0],w,v[eval0])
     assert abs(e['gain']+loss-(q[:,:,k]*wt).sum())<1.e-11
     E.append(dict(**tag,parent=parent,square=(b*b).mean(),**e))
     if rule.endswith('I') and parent.endswith('Z'):
      T.append(dict(**meta,signal=rule[0],**paired(m,v,b,mask[:,:,k])))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in np.unique(groups):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=dq[sel].sum()))
 assert len(L)==972 and len(A0)==378 and len(E)==864 and len(T)==162
 for tag,rec in [('ledger',L),('effects',E),('params',A0),('paired',T),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
