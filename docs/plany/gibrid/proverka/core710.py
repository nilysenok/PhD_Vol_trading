from core709 import *
def matched(panel):
 N=panel.shape[1];sh=(N,N,panel.shape[2]);c=np.zeros((N,3),'<i4')
 if len(panel)<23:return c,np.zeros((N,9)),np.zeros(sh)
 seen=np.isfinite(panel[-23:])
 b=np.where(seen,panel[-23:],0.)
 n=np.zeros(sh,dtype='i4');m=np.zeros(sh)
 for a,row in zip(seen[:-1],b[:-1]):
  joint=a[:,None]&a[None,:]
  n+=joint
  m+=joint*np.square(row)[:,None]
 m/=np.maximum(n,1)
 ok=(n>=2)&seen[-1][:,None]&seen[-1][None,:]
 ok[np.arange(N),np.arange(N)]=False
 ok&=ok.sum(2,keepdims=True)>=3
 count=ok.sum(2)
 c[:,0]=(count>=3).sum(1)
 c[:,1]=count.sum(1)
 c[:,2]=c[:,0]>0
 loc=np.where(ok,np.arange(sh[-1]),-1)
 prev=np.roll(np.maximum.accumulate(loc,axis=-1),1,axis=-1)
 prev=np.where(prev<0,loc.max(2,keepdims=True),prev)
 own=np.broadcast_to(b[-1][:,None],sh)
 shifted=np.take_along_axis(own,prev,axis=2)
 def trans(body):
  sq=body*body
  u=np.divide(sq-m,sq+m,out=np.zeros(sh),where=ok&(sq+m>0))
  return u,np.maximum(u,0.),np.maximum(-u,0.),np.sign(body)
 def avg(x):return x.sum(2)/np.maximum(count,1)
 def swap(x):return x.swapaxes(0,1)
 u,p,a,s=trans(own)
 def channels(j):
  v,q,b,t=map(swap,j)
  return [avg(u*v)-avg(u)*avg(v),avg(s*t*p*q),avg(a*q-p*b)]
 level=[avg(u)*swap(avg(u)),avg(p*swap(p)),avg(a*swap(p)+p*swap(a))]
 X=channels((u,p,a,s));L=channels(trans(shifted))
 for channel in X[:2]+level:assert np.max(abs(channel-channel.T))<1e-13
 assert np.max(abs(X[2]+X[2].T))<1e-13
 for k in (1,2):assert np.max(abs(X[k])-level[k])<=1.e-13
 values=np.stack([q for group in zip(X,L,level) for q in group],axis=-1)
 result=values.sum(1)/np.maximum(1,c[:,0:1])
 assert abs(fsum(result[:,6]*c[:,0]))<=1.e-10
 assert np.isfinite(result).all() and not result[c[:,2]==0].any()
 return c,result,m
def features(panel,idx,points):
 C=[];X=[]
 for k,end in enumerate(idx):
  c,x,m=matched(panel[max(0,end-23):end]);C.append(c);X.append(x)
  if k in points:
   px=panel[:end].copy()
   for l,r in zip((c,x,m),matched(px)):np.testing.assert_equal(l,r)
   for i,j in zip(*np.nonzero(c[:,0,None]*np.ones((1,len(c))))):
    for a in range(m.shape[2]):
     h=px[-23:-1,[i,j],a]
     joint=h[np.isfinite(h).all(1),0]
     assert m[i,j,a]==sum(float(t)*float(t) for t in joint)/max(len(joint),1)
 return np.array(C),np.array(X)
def design710(c,x):
 out=np.zeros((*c.shape[:2],15))
 out[:,:,2]=c[:,:,2]
 out[:,:,5:14]=x
 out[:,:,-1]=np.arange(c.shape[1])
 return out
