import numpy as np
from core592 import H,NAMES,base
signals='ACJTL'
rules=['B','XP','T','P','OR']+[z+k+'_'+f for z in signals for k in 'PNR' for f in 'BX']
def action(bank,h):
 assert bank.shape[1:]==(17,4) and np.isfinite(bank).all() and (bank>0).all()
 B=bank[:,:,0];X=bank[:,:,1+H.index(h)]
 q=(bank[:,:,1:]-B[:,:,None])/(bank[:,:,1:]+B[:,:,None])
 a=q[:,:,H.index(h)]
 Z=np.stack([abs(a),a*(a.sum(axis=1,keepdims=True)-a)/16,-a*a/16,a*(q[:,:,0]-q[:,:,2])/2,(a*a if h==1 else (-a*a if h==22 else a*(q[:,:,0]-a)))/2],axis=2)
 assert abs(Z).max()<=1
 M=np.maximum(B,X);t=(abs(X-B)/M)[:,:,None];m=(np.minimum(B,X)/M)[:,:,None]
 c=np.arctanh((2*t)/(3+t));w=c*abs(a)[:,:,None]
 mass=w.sum(1,keepdims=True)
 u=np.divide((Z*w).sum(1,keepdims=True),mass,where=mass>0,out=np.zeros_like(Z[:,:1]))
 p=w*(Z-u)/2
 tar=np.stack([p,-p,w*Z/2],axis=-1)
 r=np.divide(np.tanh(tar),t[...,None],where=t[...,None]>0,out=np.zeros_like(tar))
 norm=2*r/(1+np.sqrt(1+4*m[...,None]*r**2))
 assert abs(norm).max()<=.5+1e-15
 d=norm*(np.sign(X-B)/M)[:,:,None,None]
 err=np.arctanh(d*X[:,:,None,None])-np.arctanh(d*B[:,:,None,None])-tar
 assert abs(err).max()<1.e-11 and abs(tar[...,:2].sum(1)).max()<1.e-11
 return M,d,tar,err,Z
def coverage(bank,h):
 M,d,tar,err,_=action(bank,h)
 for i,sig in enumerate(signals):
  v=d[:,:,i,0]
  live=abs(M*v)>1.e-12
  def diff(a):return int((abs(M*(v-a)).max(0)>1.e-12).sum())
  nlive=int(live.any(0).sum());days=int(live.any(1).sum());dist=diff(d[:,:,i,2])
  pair=amp=-1
  if sig in 'CT':
   pair=diff(d[:,:,i+1,0]);amp=diff(d[:,:,0,0])
  ok=days>=22 and nlive==17 and dist>=9 and (pair<0 or min(pair,amp)>=9)
  yield dict(signal=sig,days=days,names=nlive,distinct=dist,pair=pair,amplitude=amp,balance=abs(tar[:,:,i,:2].sum(1)).max(),error=abs(err[:,:,i,:]).max(),active=int(ok))
