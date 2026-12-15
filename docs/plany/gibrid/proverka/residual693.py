from audit693 import *
import sys
def station(k,X,r,b,t):
 x=X.copy()
 if k.endswith('E'):x[:,:,:,2:]=0.
 if k.endswith('C'):x[:,:,:,1:]=0.
 z=(x*b).sum(-1)
 z-=z.mean(1,keepdims=True)
 a=r.mean(1,keepdims=True);p=r/np.where(a>0,17*a,1.)
 def grad(w):
  c=k[0];j=np.exp(w)
  if k.endswith('L'):
   if c=='S':u=-p+p*(w-(p*w).sum(1,keepdims=True))
   if c=='V':u=(-r+a*w)/17
   if c=='A':u=(-r+(r+a)*w/2)/17
  elif c in 'SJ':
   v=r/j;total=v.sum(1,keepdims=True)
   u=-v/np.where(total>0,total,1.)
   if c=='J':u*=a
  elif c in 'VK':
   u=(j/j.sum(1,keepdims=True)-p)*(a if c=='V' else a>0)
  elif c=='A':
   q=np.sqrt(j);d=r/q
   u=(q*d.mean(1,keepdims=True)-d*q.mean(1,keepdims=True))/17
  else:u=-r/j/17
  u-=u.mean(1,keepdims=True)
  val=(x*u[:,:,:,None]).sum(0)
  return val.sum(0,keepdims=True) if k.endswith('G') else val
 if k.endswith('G'):
  eq(b,np.broadcast_to(t,b.shape));penalty=t[None]*22.
 else:
  eq(t,np.zeros_like(t) if k.endswith('D') else b.sum(0)/18.)
  penalty=22*(b-t)
 result=(abs(grad(z)+penalty).max((0,2))/(1+abs(grad(np.zeros_like(z))).max((0,2)))).max()
 return result
def validate(folder,ending):
 co=load(folder/('coeff'+ending+'.csv')).set_index(['branch','block','rule','ticker','h'])
 obs=load(folder/('fit'+ending+'.csv')).set_index(['branch','block','rule']).residual
 peak=delta=0.;num=0
 for key,row,stamp,axes,v,ok,F,W in archive():
  r=outcomes(axes,v[ok],F[ok])
  for k in CODES:
   label=(*key.values(),k)
   names=pd.MultiIndex.from_product([[key['branch']],[key['block']],[k],NAMES,H])
   m=co.reindex(names)
   b=m[['b0','bx','bz','bu']].to_numpy().reshape(17,3,4)
   t=m[['t0','tx','tz','tu']].to_numpy().reshape(17,3,4)
   eq(t,np.broadcast_to(t[0],t.shape))
   res=station(k,W[ok],r,b,t[0])
   peak=max(peak,res);delta=max(delta,abs(obs[label]-res))
   assert res<=1.e-10 and abs(obs[label]-res)<1.e-12,(label,res,obs[label])
   num+=1
 print('PASS',folder,num,peak,delta)
if __name__=='__main__':
 if 'primary' in sys.argv:validate(P/'early_693','')
 else:validate(D,'693')
