from core716 import *
from math import fsum
def marks(ax,days,cut):
 short=[(d[d<cut],y[d<cut]) for d,y in ax]
 X=present(short,days)
 for h,pos,i,v,masks,info,p,q in label_times(short,days,cut):
  for j,ch in enumerate(CH):yield (h,ch),(pos,i,v,X[pos,i,j+1],info[:,j,0])
def fit(code,records):
 a,i,v,x,J=records
 obs=(x<2)&np.isin(J,[1,2,4,8]);a,i,v,x,J=[z[obs] for z in records]
 tab=np.bincount(8*i+4*x+np.searchsorted([1,2,4,8],J),minlength=17*8).reshape((17,2,4))
 if code=='A':assert not tab[:,:,1:3].any()
 directions=(1,8) if code=='A' else (2,4)
 ok=(tab.sum((1,2))>0).all() and min(len(np.unique(a)),len(np.unique(v)))>=22 and min(len(np.unique(v[y==k])) for y,t in [(x,(0,1)),(J,directions)] for k in t)>=2
 F=np.empty((17,3,3,4))
 if not ok:F[:]=[.5,0,0,.5] if code=='A' else [.25]*4
 else:
  personal=tab.sum(1);pooled=tab.sum(0)
  q=personal.sum(0)/tab.sum()
  Q=(personal+22*q)/(personal.sum(1)[:,None]+22)
  F[:,:,0,:]=Q[:,None,:];F[:,:,1,:]=Q[:,None,:];F[:,:,2,:]=q
  for k in range(2):
   nz=tab[:,k].sum(1)>0
   F[nz,k,1,:]=(tab[nz,k]+22*Q[nz])/(tab[nz,k].sum(1)[:,None]+22)
   if pooled[k].sum()>0:F[:,k,2,:]=(pooled[k]+22*q)/(pooled[k].sum()+22)
 assert np.isfinite(F).all() and F.min()>=0 and F.max()<=1
 np.testing.assert_allclose(F.sum(-1),1.,atol=1.e-12,rtol=0.)
 if code=='A':assert not F[...,1:3].any()
 return int(ok),F
def loss(Z,J):
 available=(J[:,None]&(1<<np.arange(4)))>0
 assert available.any(1).all()
 def minmax(a):
  return np.stack((np.where(available,a,np.inf).min(1),np.where(available,a,-np.inf).max(1)),1)
 er=Z[:,:,None,:]-np.eye(4)[None,None,:,:]
 swap=er[:,:,:,[0,2,1,3]]
 L=(er**2).sum(3)
 dir0=(Z[:,:,2,None]-Z[:,:,1,None]-np.array([0,-1,1,0]))**2/2
 sym=L-dir0
 for a,b in [(dir0,er-swap),(sym,er+swap)]:np.testing.assert_allclose(a,(b*b).sum(3)/4,atol=1e-14,rtol=0.)
 values={k:minmax(L[:,j]) for j,k in enumerate('qpg')}
 for tag,(i,k) in [('qp_',(0,1)),('qg_',(0,2)),('gp_',(2,1))]:
  A,B=Z[:,i],Z[:,k]
  G=(A*A-B*B).sum(1)[:,None]+2*(B-A)
  np.testing.assert_allclose(G,L[:,i]-L[:,k],atol=1.e-14,rtol=0.)
  values[tag]=minmax(G)
 delta=Z[:,1]-Z[:,0]
 cost=(delta*delta).sum(1)
 np.testing.assert_allclose(minmax(2*(delta-(delta*Z[:,0]).sum(1)[:,None]))-cost[:,None],values['qp_'],atol=1.e-14,rtol=0.)
 values['dir_']=minmax(dir0[:,0]-dir0[:,1])
 values['sym_']=minmax(sym[:,0]-sym[:,1])
 total=values['dir_']+values['sym_']
 assert np.all(total[:,0]<=values['qp_'][:,0]+1e-14) and np.all(total[:,1]>=values['qp_'][:,1]-1e-14)
 keep=available.sum(1)==1
 np.testing.assert_allclose(total[keep],values['qp_'][keep],atol=1e-14,rtol=0.)
 return {**{k+t:b[:,i] for k,b in values.items() for i,t in enumerate(('lo','hi'))},'price':cost}
def issue(ax,days,train,c):
 short=[(d[d<c],y[d<c]) for d,y in ax]
 fits={key:fit(key[1],events) for key,events in marks(short,train,c)}
 X=present(ax,days)
 out={}
 for (h,ch),(ok,F) in fits.items():
  g=F[np.arange(17),X[:,:,1+CH.index(ch)]]
  out[h,ch]=(ok,g,hashlib.sha256(g.astype('<f8').tobytes()).hexdigest())
 return out
def blocks(ax,y):
 days=np.unique(np.concatenate([d for d,v in ax]))
 days=days[days>=np.datetime64('2015-01-01')]
 for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
  c=np.datetime64(period.start_time,'D')
  end=np.datetime64(period.end_time,'D')+1
  now=days[(days>=c)&(days<end)]
  train=days[days<c]
  out=issue(ax,now,train,c)
  for ix in [0,-1]:
   p=now[ix];sub=[(d[d<p],u[d<p]) for d,u in ax]
   for tag,(ok,F,_) in issue(sub,now[[ix]],train,c).items():
    assert ok==out[tag][0]
    np.testing.assert_equal(out[tag][1][[ix]],F)
  for tag,rec in marks(ax,now,end):
   yield str(period),*tag,*out[tag],rec
