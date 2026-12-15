from pre746 import *
from core592 import base
from pre728 import axis
def generate():
 seal('PREFREEZE746.txt')
 assert (D/'AUDIT746_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate746.csv').passed.all()
 for meta,s,cut,F,m,raw in stream():
  br,b,h=meta.values()
  if b=='2015Q1' and h==1:
   old={k:[[] for c in marks] for k in H}
   axes=axis(raw)
  if h==1:
   t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  pars=[];acts=[];e=exposure(m)
  for j,k in enumerate(marks):
   a,d,p=fit(old[h][j],cut)
   pars.append(dict(**meta,signal=k,alpha=a,beta=d,**{f'{part}_{n}':v for n,row in zip(NAMES,p) for part,v in zip('BLD',row)}))
   acts.append(issue(e[:,:,j],(a,d,p)))
  act=np.concatenate(acts,axis=2)
  f=np.concatenate([F,F[:,:,1,None]/(1+act)],axis=2)
  assert f.shape==(len(s),17,17) and (f>0).all() and np.isfinite(f).all()
  y,v,train=label(raw,s,h)
  yield meta,s,f,pars,act,t,y,v
  if 'Q' in b:
   x,i=np.where(train)
   for j in range(3):old[h][j].append((s[x],i,v[train],e[x,i,j],y[train]/F[x,i,1]))
def decide(L,G):
 z=load(D/'support746.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in marks:
   flags=[];name=k+'I'
   for b,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,b,h),'active'] and min(a.loss['XP'],*[a.loss[k+c] for c in 'LDS'])-a.loss[name]>1e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int(((tab[['XP',k+'S']].min(1)-tab[name])>1e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def run():
 L=[];G=[];A=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,params,b,t,y,v in generate():
  A+=params
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  r=y[eval0]/f[:,:,1][eval0]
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
    other=b[:,:,j-4][eval0] if rule.endswith('I') else None
    e=effect(b[:,:,j-5][eval0],r,w,v[eval0],other)
    assert abs(e['gain']+loss-(q[:,:,1]*wt).sum())<1.e-11
    E.append(dict(**tag,**e))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=dq[sel].sum()))
 assert len(L)==918 and len(A)==162 and len(E)==648
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
