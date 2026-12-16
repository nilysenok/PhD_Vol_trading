from pre816 import *
from math import fsum
from core796 import project
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
candidates=[p+k+'_J' for p in ('','Z') for k in parents]
def parent(rule):
 pref=rule[:-3]
 return pref+parents[rule[-3]]
def generate():
 seal('READY816.txt');seal('PREFREEZE816.txt')
 assert (D/'AUDIT816_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate816.csv').passed.all()
 ref=load(D/'support816.csv').fillna('').set_index(['branch','block','h'])
 saved={}
 for row,meta,axes,s,x,F,y,v,live,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  assert ref.loc[key].to_dict()=={k:r for k,r in row.items() if k not in meta}
  hist=saved.setdefault((meta['branch'],meta['h']),[])
  pars=[];given={};B=F[:,:,0];X=F[:,:,1]
  if warm:
   a=np.zeros((len(ids),max(ct),16))
   q=np.zeros((*a.shape[:2],4));means=np.zeros((len(ids),16))
   locked=np.concatenate(hist)
   assert len(locked)==len(past[0])
   for j,i in enumerate(ids):
    keep=past[1]==i;z=past[2][keep]
    means[j]=z.mean(axis=0)
    a[j,:ct[i]]=z-means[j]
    q[j,:ct[i]]=locked[keep,0,None]/locked[keep,1:]
  for rule in levels:
   child=rule not in length
   if child:
    k,mode=rule.split('_');index=list(parents).index(k)
    cols=[10+2*index+int(mode=='C')]
    control=given[parents[k]];dep=1+index
   else:
    cols=list(range(length[rule]));mode='J'
    control=X;dep=0
   b=np.zeros_like(X);norms=np.zeros(17);slope=np.zeros(17);grad=0.
   if warm:
    z=np.ascontiguousarray(a[:,:,cols])
    target=q[:,:,dep]
    beta,grad=aggregate(z,target) if mode=='G' else fit(z,target,'J' if mode=='C' else mode)
    assert np.isfinite(grad) and grad<=1e-11
    norms[ids]=np.linalg.norm(beta,axis=1)
    if child:slope[ids]=beta[:,0]
    for j,i in enumerate(ids):
     b[:,i]=project(x[:,i][:,cols],means[j,cols],live[:,i],beta[j])
   for i,nm in enumerate(NAMES):
    pars.append(dict(rule=rule,ticker=nm,rows=ct[i],norm=norms[i],grad=grad,slope=slope[i]))
   assert not b[:,ct<22].any() and not b[~live].any()
   given[rule]=control*np.exp(b)
  if 'Q' in meta['block']:
   hist.append(capture(y[sel],X[sel],{k:given[k][sel] for k in parents.values()}))
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  extra=np.stack([given[k] for k in levels]+[menu(B,X,given[k]) for k in levels],axis=2)
  assert (extra[~live]==X[~live,None]).all()
  yield meta,s,np.concatenate([F,extra],2),np.log(extra/X[:,:,None]),pars,t,y,v
def decide(L,G):
 z=load(D/'support816.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in candidates:
   pref=name[:-3];k=name[-3]
   flags=[];controls=['XP']+[pref+r for r in length]+[pref+k+'_'+mode for mode in ('G','Dg','C')]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res

def accounting(j,q,y,v,wt,f,bet):
 ev=y>0;wp=np.broadcast_to(wt,y.shape)[ev];b=bet[:,:,j-5][ev]
 rho=y[ev]/f[:,:,1][ev]
 a=fsum(wp*rho*b);c=-fsum(wp*b);p=fsum(wp*rho*(np.expm1(-b)+b))
 assert p>=0 and abs(a+c-p-fsum(wp*(q[:,:,1][ev]-q[:,:,j][ev])))<1e-11
 return dict(signal=a,offset=c,cost=p)
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[];days=[]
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
   if rule in candidates[3:]:
    idx=rules.index(parent(rule))
    delta=(q[:,:,idx]-q[:,:,j])*wt
    change=(f[:,:,idx]!=a)&eval0
    toB=change&(a==f[:,:,0]);toX=change&(a==f[:,:,1])
    assert np.array_equal(change,toB|toX)
    gainB=fsum(delta[toB]);gainX=fsum(delta[toX])
    assert abs(gainB+gainX-fsum(delta.flat))<1e-13
    S.append(dict(**tag,toB=toB.sum(),toX=toX.sum(),gainB=gainB,gainX=gainX))
   if 'Q' in meta['block']:continue
   if rule in candidates:
    xp=((q[:,:,1]-q[:,:,j])*wt).sum(1)
    own=((q[:,:,rules.index(parent(rule))]-q[:,:,j])*wt).sum(1)
    score={r['rule']:r['loss'] for r in L[-j-1:]}
    for d,against in [(xp,'XP'),(own,parent(rule))]:assert abs(fsum(d)+loss-score[against])<1e-11
    days.extend(dict(**meta,rule=rule,date=str(d0),xp=a0,own=b0) for d0,a0,b0 in zip(s,xp,own))
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))

 assert len(L)==1998 and len(E)==1728 and len(A)==14688 and len(S)==162
 for tag,rec in [('ledger',L),('effects',E),('params',A),('switches',S),('groups',G),('days',days),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
