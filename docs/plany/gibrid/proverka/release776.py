from pre776 import *
from core592 import base,axis
from math import fsum
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY776.txt');seal('PREFREEZE776.txt')
 assert (D/'AUDIT776_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate776.csv').passed.all() and len(set(rules))==27
 ref=load(D/'support776.csv').set_index(['branch','block','h'])
 archives={}
 for row,meta,s,z,a,hs,F,y,v,m in prepare():
  br,b,h=meta.values();active=row['active']
  key=tuple(meta.values())
  old=archives.setdefault((br,h),[])
  assert all((pd.isna(ref.at[key,k]) if r=='' else ref.at[key,k]==r) for k,r in row.items() if k not in meta)
  f,pars=issue(z,F[:,:,1],old,active)
  assert all(t['n']==row['ready'] for t in pars[:3]) and sum(t['n'] for t in pars[3:])==row['ready']
  assert abs(pars[0]['weight']-row['dates'])<1e-10
  assert (f[z[:,:,0]==0]==F[:,:,1][z[:,:,0]==0,None]).all()
  axes=axis(a)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([F,f],2),None,pars,t,y,v
  if 'Q' in b:old.append(list(batch(s,m,v,y,F[:,:,1],z,hs)))
def decide(L,G):
 z=load(D/'support776.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in 'ABCI':
   flags=[];name=k+'_F'
   controls=['XP','IM' if k=='I' else 'M']+[k+'_'+r for r in ['D','Q','P','N0']]+(['B_F'] if k=='I' else [])
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,q,y,v,wt,f,bet):
 ev=y>0
 wp=np.broadcast_to(wt,y.shape)[ev]
 b=f[:,:,j-1][ev]/f[:,:,j][ev]-1;level=6 if j==23 else 5
 linear=wp*b*(1-y[ev]/f[:,:,j-1][ev]);price=wp*(b-np.log1p(b));gain=linear-price
 assert price.min()>=-1e-18
 age=np.bincount(np.unique(v[ev],return_inverse=True)[1],weights=gain)
 gap=lambda i,l:fsum(wp*(q[:,:,i][ev]-q[:,:,l][ev]))
 assert abs(fsum(gain)-gap(j-1,j))<1e-11
 return dict(linear=fsum(linear),price=fsum(price),gain=fsum(gain),negative=fsum(gain[gain<0]),calibration=gap(1,level),isolated=gap(level,j-1),dates=len(age),wins=(age>1e-12).sum(),top=age.max(),bottom=age.min())
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,bet,pars,t,y,v in generate():
  A.extend([dict(**meta,**r) for r in pars])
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
   L.append(dict(**tag,loss=loss,mae=(abs(err)*wt).sum(),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=digest(a)))
   if rule.endswith("_F"):E.append(dict(**meta,signal=rule[0],**accounting(j,q,y,v,wt,f,bet)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==1458 and len(E)==216 and len(A)==1080
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
