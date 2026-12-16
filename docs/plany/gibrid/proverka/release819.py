from pre819 import *
from math import fsum
candidates=['C_J','D_J','L_J']
rules='B XP T P OR T0'.split()+[k+'_'+v for k in sets for v in ('G','Dg','J')]
def parent(rule):return 'O_J' if rule=='C_J' else 'C_J'
def lifted(z,mu,scale,live,beta):
 w=(z-mu)/scale
 c=np.any(np.abs(w)>1+1e-12,axis=1)&live
 return np.where(live,np.einsum('ij,j->i',np.clip(w,-1.,1.),beta),0.),int(sum(c))
def generate():
 seal('READY819.txt');seal('PREFREEZE819.txt')
 assert (D/'AUDIT819_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate819.csv').passed.all()
 ref=load(D/'support819.csv').fillna('').set_index(keys)
 saved={}
 for row,rows,meta,axes,s,F,T,x,live,i,z,y,v,now,ct,ids,warm in inputs():
  key=tuple(meta.values())
  assert ref.loc[key].to_dict()=={k:r for k,r in row.items() if k not in meta}
  hist=saved.setdefault((meta['branch'],meta['h']),[])
  pars=[];given=[];counts=[];X=F[:,:,1]
  if warm:
   a=np.zeros((len(ids),max(ct),19))
   q=np.zeros(a.shape[:2]);means=np.zeros((len(ids),19));scales=means.copy()
   locked=np.concatenate(hist)
   assert len(locked)==len(i)
   for j,k in enumerate(ids):
    keep=i==k
    a[j,:ct[k]],means[j],scales[j]=normalize(z[keep])
    q[j,:ct[k]]=locked[keep]
  for rule in rules[6:]:
   name,mode=rule.split('_');cols=sets[name]
   b=np.zeros_like(X);norms=np.zeros(17);grad=0.;clipped=0
   if warm:
    beta,grad=solve(np.ascontiguousarray(a[:,:,cols]),q,mode)
    assert np.isfinite(grad) and grad<=1e-11
    norms[ids]=np.linalg.norm(beta,axis=1)
    for j,k in enumerate(ids):
     b[:,k],n=lifted(x[:,k][:,cols],means[j,cols],scales[j,cols],live[:,k],beta[j])
     clipped+=n
   for idx,nm in enumerate(NAMES):
    pars.append(dict(rule=rule,ticker=nm,rows=ct[idx],norm=norms[idx],grad=grad))
   assert not b[:,ct<22].any() and not b[~live].any()
   val=T*np.exp(b);given.append(val)
   if 'Q' not in meta['block']:counts.append(dict(**meta,rule=rule,changed=np.count_nonzero(val!=T),clipped=clipped))
  if 'Q' in meta['block']:hist.append(y[now]/T[now])
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  extra=np.stack(given,axis=2)
  assert (extra[~live]==T[~live,None]).all()
  yield meta,s,np.concatenate([F,T[:,:,None],extra],2),np.log(extra/X[:,:,None]),pars,t,y,v,counts
def decide(L,G):
 z=load(D/'support819.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in candidates:
   flags=[];k=name[0]
   alt=dict(C='H_J',D='V_J',L='W_J')[k]
   controls=['XP','T0','O_G','O_Dg','O_J',k+'_G',k+'_Dg',alt]
   if k!='C':controls.append('C_J')
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res

def accounting(j,q,y,v,wt,f,bet):
 ev=y>0;wp=np.broadcast_to(wt,y.shape)[ev];b=bet[:,:,j-6][ev]
 rho=y[ev]/f[:,:,1][ev]
 a=fsum(wp*rho*b);c=-fsum(wp*b);p=fsum(wp*rho*(np.expm1(-b)+b))
 assert p>=0 and abs(a+c-p-fsum(wp*(q[:,:,1][ev]-q[:,:,j][ev])))<1e-11
 return dict(signal=a,offset=c,cost=p)
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[];days=[]
 for meta,s,f,bet,pars,t,y,v,counts in generate():
  S.extend(counts)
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
   L.append(dict(**tag,loss=loss,mae=(abs(err)*wt).sum(),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=hashlib.sha256(buf).hexdigest()))
   if j>=6:E.append(dict(**meta,rule=rule,**accounting(j,q,y,v,wt,f,bet)))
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

 assert len(L)==1458 and len(E)==1134 and len(A)==19278 and len(S)==126
 for tag,rec in [('ledger',L),('effects',E),('params',A),('counts',S),('groups',G),('days',days),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
