from core746 import label
from core592 import H,base,NAMES,np
from math import fsum
signals='ICTPEK'
rules=['B','XP','T','P','OR']+[z+k+'_'+f for z in signals for k in 'RFD' for f in 'BX']
def record(s,F,y,v,mask):
 a,i=np.nonzero(mask)
 return s[a],i,v[mask],y[mask]/np.sqrt(F[:,:,0][mask]*F[:,:,1][mask])
def table(old,c):
 if not old:return np.empty(0,dtype='datetime64[D]'),np.empty((0,17))
 s,i,v,z=map(np.concatenate,zip(*old))
 assert np.all((s<v)&(v<c)) and (z>0).all() and np.isfinite(z).all()
 dv,j=np.unique(v,return_inverse=True)
 vals=np.full((len(dv),17),np.nan)
 vals[j,i]=z
 assert np.isfinite(vals).sum()==len(z)
 return s,vals
def split(vals,i):
 z=vals[:,i];own=z[np.isfinite(z)];peer=np.delete(vals,i,1)
 m=np.isfinite(peer).sum(1)
 q=np.nansum(peer,axis=1)[m>0]/m[m>0]
 p=peer>2
 return own,q,peer[p]-2,p.any(1).sum()
def stats(vals,i):
 z,q,_,nt=split(vals,i)
 return dict(ticker=NAMES[i],n=len(z),k=int((z>2).sum()),peer_days=len(q),tail_days=nt,ready=int(len(z)>=22 and len(q)>=22 and nt>=2))
def smooth(z):
 w=np.exp2(-np.arange(len(z)-1,-1,-1)/22)
 return (22+fsum(z*w))/(22+fsum(w))
def fit(vals,i):
 z,q,tail,_=split(vals,i)
 n=22+len(z)
 I=(22+fsum(z))/n
 K=(22+fsum(np.minimum(z,2)))/n
 k=(z>2).sum()
 T=K+k*fsum(tail)/(n*len(tail))
 assert abs(K+fsum(z[z>2]-2)/n-I)<=1e-12*max(1,I)
 if not k:assert T==K==I
 return np.array([I,smooth(q),T,smooth(z),(22+fsum(q))/(22+len(q)),K])
def shifts(B,X,m,on):
 G=np.sqrt(B*X)
 nu=G[:,None]*m
 l=np.minimum(B,X)[:,None];M=np.maximum(B,X)[:,None];tau=.5/M
 lo=nu<l;hi=nu>M
 def opt(f):return np.clip((f-nu)/(nu*f),-tau,tau)
 F=opt(X[:,None]);bad=(X-B)[:,None]*F<0
 d=np.stack([np.where(lo,opt(l),np.where(hi,opt(M),0.)),F,np.where(bad,0.,F)],axis=2)
 cnt=np.stack([lo.sum(0),(~(lo|hi)).sum(0),hi.sum(0),bad.sum(0)],axis=1)
 if not on:d.fill(0);cnt.fill(0)
 return d,cnt
