from core726 import observations,H,NAMES,np
from math import erf,log,sqrt,exp,fsum
from scipy.special import logsumexp
laws='ELMXWU'
e=7/9
w=log(2)
t=1/sqrt(e)
q=abs(3/(3+t*t+1j*t))
a=log(4)/3
Q=dict(X=exp(-a)-exp(-4*a),L=erf(w/sqrt(2*e)),W=1-exp(-6*w/sqrt(13)))
Q['U']=max(Q.values())
def logs(r):
 assert np.isfinite(r).all() and (r>0).all()
 event=(r>=.5)&(r<=2)
 z={k:np.log1p(event/v)-w for k,v in Q.items()}
 z['E']=np.log1p(4*(r*np.exp(-r)))-w
 z['M']=np.log1p((np.cos(t*np.log(r))-q)/2)
 result=np.column_stack([z[k] for k in laws])
 assert np.isfinite(result).all() and np.exp(result).min(initial=1)>0
 return result
def block(axes,days,F):
 assert np.isfinite(F).all() and (F>0).all()
 data={};inc=np.zeros((len(days),17,3,len(laws)))
 seen=np.zeros((len(days),17,3),bool)
 for i,(ds,y) in enumerate(axes):
  for j,h in enumerate(H):
   x=observations(ds,y,days,F[:,i,j],h,NAMES[i])
   s,v,r,z=x
   assert np.array_equal(ds[ds.searchsorted(v)-h],s)
   assert np.all(v<=days[-1]) and (s>=days[0]).all()
   k=days.searchsorted(v)
   assert len(k)==len(np.unique(k)) and not seen[k,i,j].any()
   seen[k,i,j]=True
   delta=logs(r)
   inc[k,i,j]=delta
   data[i,h]=s,v,z,delta
 return data,inc,seen
def trajectory(delta):
 assert delta.shape[1:]==(17,3,6)
 paths=np.cumsum(delta,axis=0)
 def aggregate(arr):return logsumexp(arr,axis=1)-log(arr.shape[1])
 for h in (0,*H):
  subset=lambda x:x.reshape(len(x),51,6) if h==0 else x[:,:,H.index(h)]
  K=subset(paths)
  end=K[-1]
  path=aggregate(K)
  final=aggregate(end[None,:,:]-subset(delta))
  peak=np.maximum.accumulate(np.maximum(path,0.),axis=0)
  share=np.exp(end.max(0)-logsumexp(end,axis=0))
  for j,law in enumerate(laws):
   stats=dict(log=path[-1,j],maximum=peak[-1,j],drawdown=(peak[:,j]-path[:,j]).max(initial=0.),low=final[:,j].min(),high=final[:,j].max(),share=share[j],positive=int((end[:,j]>0).sum()))
   yield law,h,path[:,j],stats
