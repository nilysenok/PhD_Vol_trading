from pre800 import *
from math import fsum
assert len(set(rules))==23
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY800.txt');seal('PREFREEZE800.txt')
 assert (D/'AUDIT800_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate800.csv').passed.all()
 ref=load(D/'support800.csv').fillna('').set_index(['branch','block','h'])
 for row,_,_,(meta,s,F,t,y,v,pack,warm) in prepare():
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  A=np.zeros((*t.shape,6));beta=np.zeros((17,6))
  for i,(ok,x,z,ys,bs) in enumerate(pack):
   if not (warm and ok):continue
   beta[i]=roots(x,ys/bs)
   A[:,i]=z*beta[i]
  B=F[:,:,0,None];xp=F[:,:,1,None];k=xp/B
  bound=.5/np.maximum(k,1)
  a=np.clip(A,-bound,bound)
  pars=[dict(rule=r,ticker=nm,beta=beta[i,j],limited=(a[:,i,j]!=A[:,i,j]).sum()) for j,r in enumerate(signals) for i,nm in enumerate(NAMES)]
  new=np.stack([B/(1+A),B/(1+a),xp/(1+k*a)],axis=3).reshape(len(s),17,18)
  d=(np.stack([A,a,a],axis=3).reshape(len(s),17,18))/B
  yield meta,s,np.concatenate([F,new],2),d,pars,t,y,v
def decide(L,G):
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name,k in zip('WUS','HDR'):
   req=[(name+'_X','XP'),(name+'_X',k+'_X'),(name+'_C','B'),(name+'_C',k+'_C'),(name+'_B','B')]
   flags=[]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=all(a.loss[j]-a.loss[i]>1.e-12 for i,j in req)
    flags.append(bool(good and a.rmse[name+'_X']<=a.rmse['XP'] and a.mae[name+'_X']<=a.mae['XP']))
   count=int(np.logical_and.reduce([tab[j]-tab[i]>1.e-12 for i,j in req]).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,q,y,v,wt,f,bet):
 ev=y>0;wp=np.broadcast_to(wt,y.shape)[ev];d=bet[:,:,j-5][ev];k=int(rules[j][-1]=='X')
 a=fsum(wp*np.log1p(f[:,:,k][ev]*d));c=fsum(wp*y[ev]*d)
 assert abs(a-c-fsum(wp*(q[:,:,k][ev]-q[:,:,j][ev])))<1e-11
 p=0.
 if k:
  p=fsum(wp*(np.log1p(f[:,:,1][ev]*d)-np.log1p(f[:,:,0][ev]*d)))
  assert abs(p-fsum(wp*(q[:,:,1][ev]-q[:,:,j][ev]-q[:,:,0][ev]+q[:,:,j-1][ev])))<1e-11
 return dict(log=a,linear=c,bridge=p)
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

 assert len(L)==1242 and len(E)==972 and len(A)==54*17*6
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
