from pre797 import *
from core592 import base
from math import fsum
assert len(set(rules))==37
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY797.txt');seal('PREFREEZE797.txt')
 assert (D/'AUDIT797_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate797.csv').passed.all()
 ref=load(D/'support797.csv').fillna('').set_index(['branch','block','h'])
 seal('FREEZE796.txt')
 prior=load(D/'ledger796.csv').set_index(['branch','block','h','rule'])
 for row,meta,axes,s,x,F,y,v,live,past,ct,ids,warm in prepare():
  key=tuple(meta.values())
  assert ref.loc[key].to_dict()=={k:r for k,r in row.items() if k not in meta}
  b=np.zeros((*live.shape,32));pars=[]
  if warm:
   a=np.zeros((len(ids),max(ct),24))
   q=np.zeros(a.shape[:2]);means=np.zeros((len(ids),24))
   for j,i in enumerate(ids):
    keep=past[1]==i;z=past[2][keep]
    means[j]=z.mean(axis=0)
    a[j,:ct[i]]=z-means[j]
    q[j,:ct[i]]=past[-2][keep]/past[-1][keep]
  for k,rule in enumerate(rules[5:]):
   family,mode=rule.split('_');cols=sets[family]
   norms=np.zeros(17);grad=0.
   if warm:
    beta,grad=fit(np.ascontiguousarray(a[:,:,cols]),q,mode)
    assert np.isfinite(grad) and grad<=1e-11
    norms[ids]=np.linalg.norm(beta,axis=1)
    for j,i in enumerate(ids):
     b[:,i,k]=project(x[:,i][:,cols],means[j,cols],live[:,i],beta[j])
   for i,nm in enumerate(NAMES):
    pars.append(dict(rule=rule,ticker=nm,rows=ct[i],norm=norms[i],grad=grad))
  assert not b[:,ct<22].any() and not b[~live].any()
  f=F[:,:,1,None]*np.exp(b)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  for k in modes:
   a=f[:,:,rules.index('V_'+k)-5];b0=f[:,:,rules.index('E_'+k)-5]
   assert np.max(abs(a-b0))<=1.e-11 and np.max(abs(a-b0)/np.minimum(a,b0))<=1.e-11
   if warm:
    assert digest(f[:,:,rules.index('Z_'+k)-5])==prior.at[(*key,'C_'+k),'sha256']
  yield meta,s,np.concatenate([F,f],2),b,pars,t,y,v
def decide(L,G):
 z=load(D/'support797.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in ['I_J','M_J','V_J']:
   flags=[];controls=['XP']+['Z_'+r for r in modes]+[name[0]+'_'+r for r in modes[:3]]+dict(I=[],M=['I_J','F_J'],V=['M_J','G_J','R_J'])[name[0]]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active_new'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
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

  scores={r['rule']:r['loss'] for r in L[-37:]}
  for k in 'IMV':
   u=scores['Z_Dg'];v=scores['Z_J'];w=scores[k+'_Dg'];t=scores[k+'_J']
   S.append(dict(**meta,rule=k+'_J',input=u-w,joint=u-v,interaction=w+v-u-t))
 assert len(L)==1998 and len(E)==1728 and len(A)==54*17*32
 priori=load(D/'ledger796.csv').set_index(['branch','block','h','rule'])
 for row in L:
  if row['rule'].startswith('Z_'):
   prev=priori.loc[row['branch'],row['block'],row['h'],'C_'+row['rule'][2:]]
   for field in ['loss','mae','rmse']:assert abs(row[field]-prev[field])<=1.e-11
 for tag,rec in [('ledger',L),('effects',E),('params',A),('contrasts',S),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
