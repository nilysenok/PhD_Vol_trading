from core721 import *
from core687 import labels
from math import fsum
CH='ABC'
FAM={k:k+'T' for k in CH}
RULES='B XP T P OR'.split()+[k+r for k in CH for r in 'TGPXYD']
axes={'Z':np.ones(3),'W':np.array([-25,-13,38])/38,'V':np.array([-17,21,-4])/21}
main=dict(zip(CH,'VZW'));other={'A':'J','B':'B0','C':'R'}
def plan(ch):
 key=main[ch];alts=[j for j in axes if j!=key]
 return list(zip('TXYD',[ch]*3+[other[ch]],[key]+alts+[key]))
def calendar(days,cal,edge):
 use=days[days<edge]
 out=np.full((len(use),17,3),np.datetime64('NaT','D'))
 for i,t in enumerate(cal):
  d=t[t<edge];j=d.searchsorted(use)
  hits=np.flatnonzero(np.isin(use,d))
  for k,h in enumerate(H):
   rows=hits[j[hits]+h<len(d)]
   end=d[j[rows]+h]
   out[rows,i,k]=np.where((NAMES[i]=='IRAO')&(end==BAD),np.datetime64('NaT','D'),end)
 np.testing.assert_equal(out,labels(days,cal,edge))
 assert np.all(out[~np.isnat(out)]<edge)
 return out
def support(meta,V,past,now):
 avail=~np.isnat(V)
 full=avail.all(2)
 partial=(avail&~full[:,:,None]).sum(0)
 rows=[];enabled={}
 for ch in CH:
  keep=full&active(past[:,:,cols.index(ch)])
  count=keep.sum(0);today=active(now[:,:,cols.index(ch)]).sum(0)
  origins=keep.any(1).sum()
  pooled={f'v{h}':len(np.unique(V[:,:,k][keep])) for k,h in enumerate(H)}
  poolok=origins>=22 and min(pooled.values())>=22
  enabled[ch]=bool(poolok and count.min()>=2)
  if enabled[ch]:assert today.min()>=1
  for i,name in enumerate(NAMES):
   rows.append(dict(**meta,channel=ch,ticker=name,full=full[:,i].sum(),**{f'p{h}':partial[i,k] for k,h in enumerate(H)},pairs=count[i],usable=today[i],origins=origins,**pooled,active=int(poolok and count[i]>=2 and today[i]>=1)))
 return rows,enabled
def total(x):
 return np.cumsum(x,axis=0)[-1] if len(x) else np.zeros(x.shape[1:])
def fit(x,mask,r,c):
 n=mask.sum(1)
 d=np.where(mask,x,0.)[:,:,None]*c
 assert np.max(abs(d),initial=0.)<=1.
 w=1./np.maximum(1,n)
 info=total((d*d).mean(2))
 def grad(theta):
  v=(d*(r-1/(1+d*theta[None,:17,None]))).mean(2)
  vg=(d*(r-1/(1+d*theta[17]))).mean(2).sum(1)*w
  return np.append(total(v),total(vg))+22*theta
 zero=grad(np.zeros(18))
 lo=np.full(18,-.5);hi=-lo
 left,right=grad(lo)>=0,grad(hi)<=0
 assert not (left&right).any()
 for _ in range(64):
  mid=.5*(lo+hi);go=grad(mid)<0
  lo=np.where(go,mid,lo);hi=np.where(go,hi,mid)
 sol=np.select([zero==0,left,right],[0.,-.5,.5],.5*(lo+hi))
 der=grad(sol)
 assert np.isfinite(der).all()
 P=sol[:17];G=sol[17];wgt=info/(info+22)
 T=G+(P-G)*wgt
 return T,G,P,info,wgt,der
def estimate(mask,r,z,enabled,meta,records):
 out={}
 for ch in CH:
  for action,src,ax in plan(ch):
   if not enabled[ch]:continue
   T,G,P,I,w,der=fit(z[:,:,cols.index(src)],mask,r,axes[ax])
   for i,n in enumerate(NAMES):
    records.append(dict(**meta,channel=ch,action=action,signal=src,axis=ax,ticker=n,G=G,P=P[i],I=I[i],weight=w[i],theta=T[i],gradP=der[i],gradG=der[17]))
   out[ch+action]=(src,ax,T)
   if action=='T':
    out[ch+'G']=(src,ax,np.full(17,G));out[ch+'P']=(src,ax,P)
 return out
def prices(parent,now,model):
 out={}
 for k,h in enumerate(H):
  base=parent[h][:,:,[0,1,2,3,5]];x=base[:,:,1]
  mat=[]
  for key in RULES[5:]:
   if key not in model:mat.append(x);continue
   src,axis,theta=model[key]
   b=now[:,:,cols.index(src)]*theta*axes[axis][k]
   assert (abs(b)<=.5).all()
   mat.append(x/(1+b))
  out[h]=np.concatenate((base,np.stack(mat,axis=2)),axis=2)
  assert np.isfinite(out[h]).all() and (out[h]>0).all()
 return out
