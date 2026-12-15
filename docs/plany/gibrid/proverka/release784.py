from pre784 import *
from actions784 import actions,rules
from core592 import base
from math import fsum
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY784.txt');seal('PREFREEZE784.txt')
 assert (D/'AUDIT784_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate784.csv').passed.all() and len(set(rules))==35
 ref=load(D/'support784.csv').set_index(['branch','block','h'])
 ratios={}
 batch=[]
 for row,meta,axes,s,x,F,y,v,old,keep,err in prepare():
  batch.append((row,meta,axes,s,x,F,y,v,list(old),keep,err))
 for row,meta,axes,s,x,F,y,v,old,keep,err in sorted(batch,key=lambda z:(z[1]["branch"]!="full",z[1]["h"])):
  br,b,h=meta.values();rr=ratios.setdefault((br,h),[])
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  f,bet,pars,slopes=actions(x,F[:,:,1],old,rr,h)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([F,f],2),bet,pars,slopes,t,y,v
  if 'Q' in b:rr.append(err.astype(object)+U)
def decide(L,G):
 z=load(D/'support784.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in 'UVW':
   for l in 'RSZ':
    flags=[];name=k+'_'+l
    controls=['XP','F0',k+'_F',k+'_C',k+'_P']+dict(R=[],S=[k+'_R',k+'_D'],Z=['L0',k+'_S'])[l]
    if k=='W':controls+=['V_'+l,'K_'+l]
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
 w=rules[j];k=6 if w[-1]=='Z' else rules.index(w[0]+'_C')
 b=(f[:,:,k]/f[:,:,j]-1)[ev]
 a=bet[:,:,k-5][ev];step=bet[:,:,j-5][ev]-a
 slope=fsum(wp*step*(1/(1+a)-y[ev]/f[:,:,6 if k==6 else 5][ev]))
 linear=wp*b*(1-y[ev]/f[:,:,k][ev]);price=wp*(b-np.log1p(b));gain=linear-price
 assert price.min()>=-1e-18 and fsum(gain)<=slope+1e-12
 age=np.bincount(np.unique(v[ev],return_inverse=True)[1],weights=gain)
 assert abs(fsum(gain)-fsum(wp*(q[:,:,k][ev]-q[:,:,j][ev])))<1e-11
 return dict(linear=fsum(linear),price=fsum(price),gain=fsum(gain),negative=fsum(gain[gain<0]),dates=len(age),wins=(age>1e-12).sum(),top=age.max(),bottom=age.min(),slope=slope)
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[]
 seal('FREEZE783.txt')
 ref=load('ledger783.csv')[['branch','block','h','rule','sha256']].set_index(['branch','block','h','rule'])
 for meta,s,f,bet,pars,slopes,t,y,v in generate():
  A.extend([dict(**meta,**r) for r in pars]);S.extend([dict(**meta,**r) for r in slopes])
  for idx,w in enumerate(rules):
   if idx<6 or w.endswith('_F'):assert digest(f[:,:,idx])==ref.at[(*meta.values(),w),'sha256']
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
   if rule[-2:] in ("_R","_S","_Z"):E.append(dict(**meta,signal=rule[0],kind=rule[-1],**accounting(j,q,y,v,wt,f,bet)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==1890 and len(E)==648 and len(A)==216 and len(S)==3672
 for tag,rec in [('ledger',L),('effects',E),('params',A),('slopes',S),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
