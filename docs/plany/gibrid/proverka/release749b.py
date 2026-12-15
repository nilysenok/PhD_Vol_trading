from pre749 import *
from core592 import base
def generate():
 seal('PREFREEZE749.txt')
 assert (D/'AUDIT749_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate749.csv').passed.all()
 tab=load(D/'support749.csv')
 for meta,s,cut,F,ref,raw,axes in stream():
  br,b,h=meta.values()
  if b=='2015Q1' and h==1:mem={k:[] for k in H};obs={k:[] for k in H}
  if h==1:t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  B,XP=F[:,:,0],F[:,:,1];x=(XP-B)/(XP+B)
  maps=design(x);days,names,w,hist,models=history(mem[h],cut)
  status=tab[(tab.branch==br)&(tab.block==b)&(tab.h==h)]
  ready=bool(days>=22 and names==17 and ref.weak.min() and all(z['rank34']==34 and z['rank50']==50 and z['sigma2']>1.e-16 for z,g in models))
  assert len(status)==3 and np.array_equal(status.sigma2.values,[z['sigma2'] for z,g in models])
  params=[];acts=[]
  for k,key in enumerate(marks):
   p=models[k]
   if ready:
    theta=estimate(residual(hist[k],p),w,np.concatenate(obs[h]))
    a=residual(maps[k],p)
   else:theta=np.zeros(16);a=np.zeros((len(s),17,16))
   act,beta,zero,cap=actions(a,theta)
   params.append(dict(**meta,signal=key,zero=zero,cap=cap,**dict(zip(NAMES,beta))))
   acts.append(act)
  u=np.concatenate(acts,axis=2)
  f=np.concatenate([F,XP[:,:,None]/(1+u)],axis=2)
  assert f.shape==(len(s),17,17) and np.isfinite(f).all() and (f>0).all()
  y,v,m=label(raw,s,h)
  yield meta,s,f,params,u,t,y,v,m
  if 'Q' in b:
   attach(mem[h],v,m,maps)
   obs[h].append(y[m]/XP[m])
def decide(L,G):
 z=load(D/'support749.csv').groupby(['branch','block','h']).min()
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in marks:
   flags=[];name=k+'I'
   for b,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,b,h),'active'] and min(a.loss['XP'],*[a.loss[k+c] for c in 'SON'])-a.loss[name]>1e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int(((tab[['XP',k+'S']].min(1)-tab[name])>1e-12).sum())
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
    b=u[:,:,j-5]
    e=effect(b[eval0],mask[:,:,1][eval0],w,v[eval0])
    assert abs(e['gain']+loss-(q[:,:,1]*wt).sum())<1.e-11
    ln=cost=0.
    if rule.endswith('I'):
     z=effect(u[:,:,j-4][eval0],mask[:,:,1][eval0],w,v[eval0])
     ln=e['linear']-z['linear'];cost=e['cost']-z['cost']
     assert abs(ln-cost+loss-(q[:,:,j+1]*wt).sum())<1.e-11
    E.append(dict(**tag,square=(b*b).mean(),dlinear=ln,dcost=cost,**e))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in np.unique(groups):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=dq[sel].sum()))
 assert len(L)==918 and len(A0)==162 and len(E)==648
 for tag,rec in [('ledger',L),('effects',E),('params',A0),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
