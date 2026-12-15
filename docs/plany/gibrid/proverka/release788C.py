from pre788 import *
from core592 import base
from math import fsum
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def actions(live,xs,xp,fit,data,ratios):
 bet=np.zeros((*live.shape,25));pars=[]
 sigmas=theta=np.zeros(21);byname=np.zeros((17,21))
 if fit is not None:
  means,sig,C,G,proj,sigmas,x=fit
  w,ids=data
  r=np.concatenate(ratios)
  assert len(w)==len(r) and (r>0).all()
  gamma=np.linalg.solve(G,np.einsum('ij,i->j',C,w*(1-r)))
  a=np.clip(np.einsum('ij,j->i',C,gamma),-.25,.25)
  target=(r*(1+a))[:,None]
  theta=root(x,w[:,None],target,0.)
  for i in range(17):
   sel=ids==i;byname[i]=root(x[sel],1,target[sel],theta) if sel.any() else theta
  z=xs[live]-means
  c=np.column_stack([np.ones(len(z)),scale(z[:,:46],sig)])
  u=scale(z[:,46:]-np.einsum('ij,jk->ik',c,proj),sigmas)
  steps=u*byname[np.where(live)[1]]
  joint=(u[:,::7]*theta[::7])[:,:,None]
  bet[:,:,0][live]=np.clip(np.einsum('ij,j->i',c,gamma),-.25,.25)
  bet[:,:,1:][live]=np.concatenate([steps.reshape(len(z),3,7),joint],axis=2).reshape(len(z),24)
 for j,key in enumerate([k for k in rules[6:] if not k.endswith('_G')]):
  pars.append(dict(rule=key,sigma=sigmas[j],theta=theta[j],**dict(zip(NAMES,byname[:,j]))))
 assert abs(bet).max()<=.25
 f=xp[:,:,None]/(1+bet)
 f[:,:,1:]/=(1+bet[:,:,0,None])
 return f,bet,pars
def generate():
 seal('READY788C.txt');seal('PREFREEZE788.txt')
 assert (D/'AUDIT788_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate788.csv').passed.all() and len(set(rules))==30
 ref=load(D/'support788.csv').set_index(['branch','block','h'])
 ref['last']=ref['last'].fillna('')
 ratios={}
 for row,meta,axes,s,x,F,y,v,live,mask,fit,data in sorted(prepare(),key=lambda z:(z[1]["branch"]!="full",z[1]["h"])):
  br,b,h=meta.values();rr=ratios.setdefault((br,h),[])
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  f,bet,pars=actions(live,x,F[:,:,1],fit,data,rr)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([F,f],2),bet,pars,t,y,v
  if 'Q' in b:rr.append(y[mask]/F[:,:,1][mask])
def decide(L,G):
 z=load(D/'support788.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in 'FPS':
   for l in 'ODM':
    flags=[];name=k+'_'+l
    controls=['XP','K',k+'_R']+[k+'_'+v for v in dict(O='G',D='OTAM',M='HA')[l]]
    for blk,x in q.groupby('block',sort=False):
     a=x.set_index('rule')
     good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
     flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
    count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
    wins=sum(flags[:-1])
    res.append(dict(branch=br,h=h,signal=k,kind=l,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,q,y,v,wt,f,bet):
 ev=y>0
 wp=np.broadcast_to(wt,y.shape)[ev]
 k=1 if j==5 else 5
 b=bet[:,:,j-5][ev]
 linear=wp*b*(1-y[ev]/f[:,:,k][ev]);price=wp*(b-np.log1p(b));gain=linear-price
 assert price.min()>=-1e-18
 age=np.bincount(np.unique(v[ev],return_inverse=True)[1],weights=gain)
 assert abs(fsum(gain)-fsum(wp*(q[:,:,k][ev]-q[:,:,j][ev])))<1e-11
 return dict(linear=fsum(linear),price=fsum(price),gain=fsum(gain),negative=fsum(gain[gain<0]),dates=len(age),wins=(age>1e-12).sum(),top=age.max(),bottom=age.min(),changed=(abs(b)>1e-12).sum())
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[]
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
   if j>=5:E.append(dict(**meta,rule=rule,**accounting(j,q,y,v,wt,f,bet)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==1620 and len(E)==1350 and len(A)==1134
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
