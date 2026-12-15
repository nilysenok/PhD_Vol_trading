from pre801 import *
from core746 import label
from math import fsum
assert len(set(rules))==35
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY801.txt');seal('PREFREEZE801.txt')
 assert (D/'AUDIT801_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate801.csv').passed.all()
 for meta,bank,s,F,axes,raw in archive():
  h=meta['h']
  _,d,tgt,_,_=action(bank,h)
  f=F[:,:,:2][:,:,None,None,:]
  new=(f/(1+d[...,None]*f)).reshape(len(s),17,30)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  y,v,_=label(raw,s,h)
  yield meta,s,np.concatenate([F,new],2),d,tgt,t,y,v
def decide(L,G):
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in 'ACT':
   req=[(name+'P_X',k) for k in ['XP',name+'N_X',name+'R_X']]+[(name+'P_B',k) for k in ['B',name+'N_B']]
   if name!='A':
    req.extend([(name+'P_X','AP_X'),(name+'P_X',('J' if name=='C' else 'L')+'P_X')])
   flags=[]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=all(a.loss[j]-a.loss[i]>1.e-12 for i,j in req)
    flags.append(bool(good and a.rmse[name+'P_X']<=a.rmse['XP'] and a.mae[name+'P_X']<=a.mae['XP']))
   count=int(np.logical_and.reduce([tab[j]-tab[i]>1.e-12 for i,j in req]).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,q,y,wt,f,bet,tgt):
 ev=y>0;wp=np.broadcast_to(wt,y.shape)[ev];d=bet[:,:,j,0][ev];t=tgt[:,:,j,0]
 rec=dict(signal=signals[j],all_h=t.mean(),valid_h=t[ev].mean(),weight_h=fsum(wp*t[ev]),adverse=(t< -1e-12).sum())
 for k,name in enumerate('BX'):
  fd=f[:,:,k][ev]*d
  o=np.arctanh(fd)-y[ev]*d;c=-.5*np.log1p(-fd*fd)
  rec['odd_'+name]=fsum(wp*o);rec['cost_'+name]=fsum(wp*c)
  for p,sg in enumerate([1,-1]):
   err=q[:,:,k][ev]-q[:,:,5+6*j+2*p+k][ev]-sg*o+c
   assert abs(fsum(wp*err))<1e-11
 assert abs(rec['odd_X']-rec['odd_B']-rec['weight_h'])<1e-11
 return rec
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[]
 for meta,s,f,bet,tgt,t,y,v in generate():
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
   if j<5:E.append(dict(**meta,**accounting(j,q,y,wt,f,bet,tgt)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))

 assert len(L)==1890 and len(E)==270
 for tag,rec in [('ledger',L),('effects',E),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
