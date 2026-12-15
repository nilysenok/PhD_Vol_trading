"""K625 independent weighted fit and centered one-step loadings."""
from core621 import *
import core621
RULES='B XP T P OR A G F'.split()+[s+l for s in 'VDR' for l in 'RCLK']
def model(path,fxs):
 a=core621.model(path,fxs)
 return np.concatenate([a,np.broadcast_to(np.arange(17),a.shape[:2])[...,None]],axis=-1)
def moments(x,w):
 if not len(w):return np.zeros(7),np.zeros(7)
 u=np.array([fsum(t*w)/fsum(w) for t in x.T])
 constant=np.all(x==x[:1],axis=0)
 u[constant]=x[0,constant]
 sd=np.array([np.sqrt(fsum(w*e*e)/fsum(w)) for e in (x-u).T])
 return u,sd
def regressors(x,mu,sd):
 raw=np.delete(x,[1,8],axis=-1)
 return convert(raw-mu,sd)
def scorepart(r,key):
 if key=='V':return np.minimum(r-1.,0.)
 if key=='R':return np.maximum(r-1.,0.)
 return r-1.
def channel(rule):
 j='VDR'.index(rule[0])+1
 if rule.endswith('L'):j+=3
 if rule=='DK':j=1
 return j
def slope(q,x,r,i,ix,n):
 if not len(q):return np.zeros((3,17))
 e=q-(np.bincount(ix,weights=q)/n)[ix]
 num=np.bincount(i,weights=x*e,minlength=17)
 info=np.bincount(i,weights=x*x*r,minlength=17)
 raw=num/(22+info)
 return np.stack((num,info,raw-raw.mean()))
def solve(mem,c,tag,params,scale,personal):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,9))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ok=x[:,1]>0;s=s[ok];v=v[ok];x=x[ok];r=r[ok];i=x[:,8].astype(int)
 t,ix,n=np.unique(s,return_inverse=True,return_counts=True)
 w=1/n[ix]
 mu,sd=moments(np.delete(x,[1,8],axis=1),w)
 z=regressors(x,mu,sd);X=np.column_stack([np.ones(len(r)),z[:,:4]])
 for j in range(7):scale.append(dict(**tag,j=j,mu=mu[j],sigma=sd[j]))
 coeff={}
 for rule,k in [('A',2),('G',5)]:
  b,rank,grad=optimize(X[:,:k],r,w,len(t)>=22)
  coeff[rule]=b
  params.append(dict(**tag,rule=rule,n=len(r),active=len(t),last=str(v.max()) if len(r) else '',grad=grad,**{'b'+str(j):b[j] if j<len(b) else 0. for j in range(5)}))
 y=r*np.exp(-np.einsum('ij,j->i',X,coeff['G']))
 for rule in ['F']+[a for a in RULES[8:] if not a.endswith('C')]:
  if rule=='F':q=y-1.;col=np.ones(len(y))
  else:q=scorepart(y,'D' if rule.endswith('K') else rule[0]);col=z[:,channel(rule)]
  num,info,coef=slope(q,col,y,i,ix,n)
  if len(t)<22:coef[:]=0
  coeff[rule]=coef
  if rule=='F':y=y*np.exp(-coef[i])
  for j,name in enumerate(NAMES):personal.append(dict(**tag,rule=rule,ticker=name,numerator=num[j],info=info[j],a=coef[j]))
 assert np.array_equal(coeff['VK'],coeff['DK'])
 return mu,sd,coeff
def calibrated(path,x,beta):
 mu,sd,c=beta
 z=regressors(x,mu,sd)
 X=np.concatenate([np.ones_like(x[:,:,:1]),z[:,:,:4]],axis=2)
 act=x[:,:,1]
 out=[]
 for r in ('A','G'):
  lp=np.einsum('tni,i->tn',X[:,:,:len(c[r])],c[r])
  out.append(path[:,:,4]*np.exp(act*lp))
 F=out[-1]*np.exp(act*c['F'])
 out.append(F)
 for rule in RULES[8:]:
  a=np.roll(c[rule[0]+'R'],-1) if rule.endswith('C') else c[rule]
  out.append(F*np.exp(act*z[:,:,channel(rule)]*a))
 result=np.concatenate([path,np.stack(out,axis=-1)],axis=2)
 assert result.shape[-1]==20 and np.isfinite(result).all() and (result>0).all()
 assert np.all(result[:,:,5:][act==0]==path[:,:,4][act==0,None])
 np.testing.assert_allclose(np.log(result[:,:,7:]/result[:,:,[6]]).mean(1),0.,atol=1.e-13)
 return result
