from pre757 import *
from core592 import base
def generate():
 seal('PREFREEZE757.txt')
 assert (D/'AUDIT757_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'support757.csv').set_index(['branch','block','h'])
 assert load(D/'gate757.csv').passed.all()
 for meta,axes,s,cut,F,z,x,y,v,m in stream():
  br,b,h=meta.values()
  if h==1:
   if b=='2015Q1':old={h0:[] for h0 in H}
   t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  r=ref.loc[(br,b,h)]
  assert r.sha256==hashlib.sha256(z.tobytes()).hexdigest()
  hot=r.days>=22 and r.names==17 and r.fdays>=22 and r.fnames==17
  assert hot or b=='2015Q1'
  theta=fit(old[h],cut) if hot else [0]*8
  params=dict(**meta,**dict(zip(['U','V',*rules[6:]],(a/B for a in theta))))
  a,u=issue(theta,x)
  f=np.concatenate([F,F[:,:,1,None]/(1+a)],axis=2)
  assert np.isfinite(f).all() and (f>0).all() and np.abs(a).max()<=.375
  assert (a[z[:,:,0,0]<0]==0).all()
  yield meta,s,f,params,a,u,t,y,v
  if 'Q' in b:old[h].append(pack(s,v,m,y,F[:,:,1],x))
def decide(L,G):
 z=load(D/'support757.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in channels:
   flags=[];name=k+'0'
   controls=['XP','L',k+'5']+(['Z0'] if k!='Z' else [])
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,b,u,keep,r,w,v):
 action=b[:,:,j-5][keep]
 log=np.log1p(action)
 row=w*(log-action*r)
 gain=fsum(row);age=np.bincount(np.unique(v[keep],return_inverse=True)[1],weights=row)
 flips=int(((gain*(gain-age)<0)&(abs(gain)>1.e-12)&(abs(gain-age)>1.e-12)).sum())
 active=0;plus=minus=0.
 if j>5:
  parent=b[:,:,0][keep];inc=u[:,:,j-6][keep]
  p=w*(np.log1p(inc/(1+parent))-r*inc)
  active=int(np.count_nonzero(inc))
  plus=fsum(p[p>0]);minus=fsum(p[p<0])
  assert abs(plus+minus-gain+fsum(w*(np.log1p(parent)-parent*r)))<1.e-13
 return dict(linear=fsum(w*(action*(1-r))),cost=fsum(w*(action-log)),gain=gain,dates=len(age),win=int((age>1.e-12).sum()),flips=flips,active=active,benefit=plus,harm=minus)
