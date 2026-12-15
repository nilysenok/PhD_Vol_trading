"""K620 independent layer stress. One archive entry per mature quarter."""
from core616 import *
RULES="B XP M I T F P U Z CR CK LR LK DR DK".split()
def depth(v,i,e):
 order=np.argsort(v,kind='stable')
 rel=np.zeros(len(v));share=np.zeros(len(v))
 d,idx=np.unique(v[order],return_index=True)
 for group in np.split(order,idx[1:]):
  if len(group)==0:continue
  if len(set(i[group]))!=len(group):raise ValueError('duplicate label')
  second=np.partition(e[group],-2)[-2] if len(group)>1 else 0.
  share[group]=np.minimum(e[group],second)
 return share,e-share
def summary(v,i,e,u):
 assert len(v)==len(i)==len(e)==len(u)
 c,l=depth(v,i,e)
 a,b,r=(u*z[:,None] for z in [e,c,l])
 days,t=np.unique(v,return_inverse=True)
 daily=np.zeros((len(days),2));np.add.at(daily,t,a)
 return dict(rows=int(sum(e>0)),shared=int(sum(c>0)),private=int(sum(l>0)),dates=len(set(v[e>0])),
    total=a.sum(0),coherent=b.sum(0),norm=np.hypot.reduce(r,axis=0),single=np.maximum.reduce(daily,axis=0,initial=0.))
def shockarchive(axes,days,h,X,F):
 v=[];names=[];indices=[];outcomes=[]
 for i,(ds,y) in enumerate(axes):
  idx=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  for k,o in zip(idx[:-h],idx[h:]):
   r=days.searchsorted(ds[k])
   if y[o]>0 and X[r,i,0]:
    v.append(ds[o]);names.append(i);indices.append(r);outcomes.append(y[o])
 n=np.bincount(indices,minlength=len(days))
 f=F[indices,names,1:4]
 z=np.log(f[:,1:]/f[:,[0]])
 e=np.maximum(0.,np.asarray(outcomes)/f[:,0]-4.)
 u=-np.expm1(-z)/n[indices,None]
 return days[0],days[-1],len(set(indices)),summary(np.array(v),np.array(names),e,u)
def stress(past,c,q,A,n):
 assert all(d<=e<c for d,e,_,_ in past)
 assert all(past[k][0]>past[k-1][1] for k in range(1,len(past)))
 assert sum(p[2] for p in past)==n
 w={k:sum(t[k] for d,e,j,t in past) for k in ('rows','shared','private','dates')}
 L=C=D=Z=np.zeros(2)
 for d,e,j,t in past:
  Z=Z+t['total'];C=C+t['coherent'];L=np.hypot(L,t['norm']);D=np.maximum(D,t['single'])
 penalties={'Z':Z,'C':abs(C),'L':L,'D':D}
 for rule,r in penalties.items():w.update({rule+'m':r[0],rule+'i':r[1]})
 weights={}
 for r,H0 in penalties.items():
  weights[r if r=='Z' else r+'R']=logistic((q-H0)/A) if n>=22 else np.zeros(2)
  if r!='Z':weights[r+'K']=logistic((q-H0[::-1])/A) if n>=22 else np.zeros(2)
 return weights,w
def output(X,base,B,b,archive2,c,tag,weights,past,pen):
 old=combine(X,base,B,b,archive2,c,tag,weights)
 a=weights[-1]
 w,diag=stress(past,c,np.array([a['q1'],a['q2']]),a['A'],a['dates'])
 pen.append(dict(**tag,**diag))
 for r in RULES[8:]:a[r+'m'],a[r+'i']=w[r]
 t=np.log(old[:,:,4]/base)
 m=t.mean(1,keepdims=True)
 result=np.stack([old[:,:,k] for k in [0,1,2,3,4,5,7,8]]+[base*np.exp(w[r][0]*m+w[r][1]*(t-m)) for r in RULES[8:]],axis=-1)
 assert np.isfinite(result).all() and (result>0).all()
 return result
