from pre749B import *
from core592 import base
from math import fsum
def effect(b,r,w,v):
 linear=fsum(w*b*(1-r))
 cost=fsum(w*(b-np.log1p(b)))
 row=w*(np.log1p(b)-r*b)
 _,idx=np.unique(v,return_inverse=True)
 sub=np.bincount(idx,weights=row)
 gain=fsum(row)
 flips=(abs(gain)>1.e-12)&(abs(gain-sub)>1.e-12)&(gain*(gain-sub)<0)
 return dict(linear=linear,cost=cost,gain=gain,dates=len(sub),win=int((sub>1.e-12).sum()),flips=int(flips.sum()))
def generate():
 reference=load(D/'support749B.csv')
 for temp,ready,meta,s,F,banks,proj,axes,raw in moments(True):
  br,b,h=meta.values()
  if h==1:t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  status=reference[(reference.branch==br)&(reference.block==b)&(reference.h==h)]
  assert status.sigma2.tolist()==[row['sigma2'] for row in temp]
  sol=[bank.fit(p) if ready else None for bank,p in zip(banks,proj)]
  err=max([a[2] for a in sol if a is not None]+[Z])
  u=np.zeros((len(s),17,12));price=np.empty_like(u);counts=np.zeros((3,2),int)
  for ix,(B,XP) in enumerate(zip(F[:,:,0],F[:,:,1])):
   p=day(B,XP)
   q=np.array(list(map(exact,XP)))[:,None]
   for j,key in enumerate(marks):
    action,L=step(p[j],sol[j])
    counts[j]+=[int(not L),int(L==Dec('.5'))]
    sl=slice(j*4,(j+1)*4)
    price[ix,:,sl]=(q/(one+action)).astype(float)
    u[ix,:,sl]=action.astype(float)
  params=[]
  for j,key in enumerate(marks):
   beta=np.zeros(17) if sol[j] is None else sol[j][1].astype(float)
   params.append(dict(**meta,signal=key,zero=counts[j,0],cap=counts[j,1],**dict(zip(NAMES,beta))))
  f=np.concatenate([F,price],axis=2)
  assert f.shape==(len(s),17,17) and np.isfinite(f).all() and (f>0).all()
  y,v,m=label(raw,s,h)
  print(meta,'theta-system residual',err,flush=True)
  yield meta,s,f,params,u,t,y,v,m
def decide(L,G):
 z=load(D/'support749B.csv').groupby(['branch','block','h']).min()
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
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==918 and len(A0)==162 and len(E)==648
 for tag,rec in [('ledger',L),('effects',E),('params',A0),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
