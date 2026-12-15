from pre760 import *
from core592 import base
def generate():
 seal('PREFREEZE760.txt')
 assert (D/'AUDIT760_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'support760.csv').set_index(['branch','block','h'])
 assert load(D/'gate760.csv').passed.all()
 for meta,axes,s,cut,F,z,ok,x,y,v,m,sign in stream():
  br,b,h=meta.values()
  if h==1:
   if b=='2015Q1':old={h0:[] for h0 in H}
   t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  r=ref.loc[(br,b,h)]
  assert r.sha256==z.sha256 and r.raw==z.raw
  hot=ready(r)
  assert hot or b=='2015Q1'
  p=learn(old[h] if hot else [],cut)
  parent,co=p
  params=[dict(**meta,signal=k,negative=sum(z<0 for z in c[1:]),**dict(zip(['th','te','tm','pooled',*NAMES],map(float,list(parent)+c)))) for k,c in zip(signals,co)]
  a=np.zeros((*ok.shape,11))
  if hot:
   for j,i in zip(*np.where(ok)):a[j,i]=act(p,i,x[j,i])
  f=np.concatenate([F,F[:,:,1,None]/(1+a)],axis=2)
  assert np.isfinite(f).all() and (f>0).all() and np.abs(a).max()<=.375
  assert (a[~ok]==0).all()
  yield meta,s,f,params,a,t,y,v,sign
  if 'Q' in b:
   assert (v[m]<=s[-1]).all()
   ns=m.sum(1)
   old[h].extend((v[j,i],int(i),int(ns[j]),dec(y[j,i])/dec(F[j,i,1]),list(map(dec,x[j,i]))) for j,i in zip(*np.where(m)))
def decide(L,G,A):
 par=pd.DataFrame(A).set_index(['branch','block','h','signal'])
 z=load(D/'support760.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in signals:
   flags=[];name=k+'I0'
   controls=['XP','A','L',k+'G0',k+'S0']
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    row=par.loc[(br,blk,h,k)]
    good=row.negative>=9 and z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int(((tab[controls].min(1)-tab[name]>1.e-12)&(row.loc[list(NAMES)]<0)).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,b,keep,r,w,v,prec,sign):
 action=b[:,:,j-5][keep]
 log=np.log1p(action)
 row=w*(log-action*r)
 gain=fsum(row);age=np.bincount(np.unique(v[keep],return_inverse=True)[1],weights=row)
 flips=int(((gain*(gain-age)<0)&(abs(gain)>1.e-12)&(abs(gain-age)>1.e-12)).sum())
 route=logpart=plus=minus=DQ(0)
 bins=[DQ(0)]*3
 if rules[j].endswith('I0'):
  for u,g,s,l,zz,(r0,n) in zip(action,b[:,:,j-6][keep],b[:,:,j-4][keep],b[:,:,1][keep],sign[keep],prec):
   if u==g and u==s and u==l:continue
   u,g,s,l=map(dec,(u,g,s,l))
   p1,p2=parts(r0,n,u,s)
   route+=p1;logpart+=p2
   total=sum(parts(r0,n,u,g))
   if total>0:plus+=total
   else:minus+=total
   bins[1+int(zz)]+=sum(parts(r0,n,u,l))
  for diff,z in [(-1,plus+minus),(1,route+logpart),(6-j,sum(bins))]:
   parent=b[:,:,j-5+diff][keep]
   assert abs(float(z)-gain+fsum(w*(np.log1p(parent)-parent*r)))<1.e-13
 return dict(linear=fsum(w*(action*(1-r))),cost=fsum(w*(action-log)),gain=gain,dates=len(age),win=int((age>1.e-12).sum()),flips=flips,route=float(route),logpart=float(logpart),benefit=float(plus),harm=float(minus),same=float(bins[2]),opposite=float(bins[0]),zero=float(bins[1]))
def run():
 L=[];G=[];A=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,params,b,t,y,v,sign in generate():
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
    e=accounting(j,b,eval0,r,w,v,prec,sign)
    assert abs(e['gain']+loss-(q[:,:,1]*wt).sum())<1.e-11
    E.append(dict(**tag,**e))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==864 and len(A)==162 and len(E)==594
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G,A))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
