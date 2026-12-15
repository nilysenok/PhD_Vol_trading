from core768B import *
from core766 import rn
G=10000
def encode(row):
 if row[18]==0 or row[28]==0:return [0]*14
 a=[1]
 for off in (10,20):
  counts=list(map(int,row[off:off+8]));n=sum(counts)
  assert n>0
  for bit in (4,2,1,6,5,3):
   a.append(rn(G*sum(v for k,v in enumerate(counts) if k&bit==bit),n))
 a.append(rn(int(row[51])*G,U))
 return a
def features(x):
 return np.array([encode(row) for row in x.reshape(-1,53)],dtype='<i8').reshape(*x.shape[:2],14)
def donors(mask,v):
 same=v[:,:,None]==v[:,None,:]
 ok=mask[:,:,None]&mask[:,None,:]&~np.eye(mask.shape[1],dtype=bool)
 return ok.sum(2),(ok&same).sum(2)
def append(hist,s,m,v,x,z):
 loose,count=donors(m,v)
 for t,i in zip(*np.where(m)):
  assert s[t]<v[t,i]<=s[-1]
  hist[i].append((s[t],v[t,i],x[t,i],int(loose[t,i]),int(count[t,i]),bool(z[t,i])))
def archive(entries,cut):
 assert all(s<v<cut for s,v,*_ in entries)
 measured=[r for r in entries if r[2][0]]
 loose=[r for r in measured if r[3]>=9]
 use=[r for r in loose if r[4]>=9]
 count=[r[4] for r in use]
 summary=dict(nold=len(entries),measured=len(measured),loose=len(loose),n=len(use),partial=sum(c<16 for c in count),low=min(count,default=0),nz=sum(r[-1] for r in use),dates=len({r[1] for r in use}),donors=sum(count))
 return use,summary
def distribution(current,old):
 delta=old[:,1:]-current[1:]
 a=(12*G**2//50)+(delta[:,:-1]**2).sum(1)
 b=a+12*delta[:,-1]**2
 # Products need Python integers.
 p,q=int(a[0]),int(b[0])
 changed=any(i*q!=j*p for i,j in zip(a.tolist(),b.tolist()))
 w=1/np.array([a,b],dtype=np.longdouble)
 w/=w.sum(1,keepdims=True)
 tv=float(abs(w[0]-w[1]).sum()/2) if changed else 0.
 ne=1/(w**2).sum(1)
 return changed,tv,float(ne[0]),float(ne[1]),float(ne[1]/(ne[1]+22))
def inspect(current,history,ok):
 mask=current[:,0]>0
 rec=dict(seen=int(mask.sum()),actions=0,changed=0,eligible=0,tv=0.,max_tv=0.,min0=0.,mean0=0.,min1=0.,mean1=0.,personal=0.)
 if not mask.any() or len(history)<2:return rec
 old=np.array([r[2] for r in history])
 vals=[distribution(x,old) for x in current[mask]]
 changed,tv,n0,n1,personal=zip(*vals)
 rec.update(actions=len(vals),changed=sum(changed),eligible=int(np.sum(ok[mask]&changed)),tv=np.mean(tv),max_tv=max(tv),min0=min(n0),mean0=np.mean(n0),min1=min(n1),mean1=np.mean(n1),personal=np.mean(personal))
 return rec
