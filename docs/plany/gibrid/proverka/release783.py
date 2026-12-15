from pre783 import *
from core592 import base
from math import fsum
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY783.txt');seal('PREFREEZE783.txt')
 assert (D/'AUDIT783_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate783.csv').passed.all() and len(set(rules))==22
 ref=load(D/'support783.csv').set_index(['branch','block','h'])
 ratios={}
 batch=[]
 for row,meta,axes,s,x,F,y,v,old,keep,err in prepare():
  batch.append((row,meta,axes,s,x,F,y,v,list(old),keep,err))
 for row,meta,axes,s,x,F,y,v,old,keep,err in sorted(batch,key=lambda z:(z[1]["branch"]!="full",z[1]["h"])):
  br,b,h=meta.values();rr=ratios.setdefault((br,h),[])
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  f,bet,pars=issue(x,F[:,:,1],old,rr,h)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([F,f],2),bet,pars,t,y,v
  if 'Q' in b:rr.append(err.astype(object)+U)
def decide(L,G):
 z=load(D/'support783.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in 'UVW':
   flags=[];name=k+'_F'
   controls=['XP','F0',k+'_D',k+'_P',k+'_N']+dict(U=[],V=['U_F'],W=['V_F','K_F'])[k]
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
 b=bet[:,:,(j-6)//4][ev]
 linear=wp*b*(1-y[ev]/f[:,:,5][ev]);price=wp*(b-np.log1p(b));gain=linear-price
 assert price.min()>=-1e-18
 age=np.bincount(np.unique(v[ev],return_inverse=True)[1],weights=gain)
 gap=lambda i,l:fsum(wp*(q[:,:,i][ev]-q[:,:,l][ev]))
 assert abs(fsum(gain)-gap(5,j))<1e-11
 return dict(linear=fsum(linear),price=fsum(price),gain=fsum(gain),negative=fsum(gain[gain<0]),calibration=gap(1,5),dates=len(age),wins=(age>1e-12).sum(),top=age.max(),bottom=age.min())
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,bet,pars,t,y,v in generate():
  for r in pars:
   sig,kind=r.pop("rule").split("_");A.append(dict(**meta,signal=sig,kind=kind,**r))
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
 assert len(L)==1188 and len(E)==216 and len(A)==11016
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
