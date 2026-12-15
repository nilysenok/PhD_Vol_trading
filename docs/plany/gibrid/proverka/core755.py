from core753 import events,day,epoch,H,np
from functools import lru_cache
import hashlib
forms={'L':(0,2,2,2),'C':(0,1,-2,1),'T':(0,-2,0,2)}
def layout(obs):
 alls=set(obs)
 assert len(alls)==len(obs)
 mapping={}
 for x in alls:
  for j,step in enumerate((-1,0,1),1):
   t=x
   if step:
    t+=step*day
    while t in alls or t.weekday()>=5:t+=step*day
   d=(t-epoch).days
   assert d not in mapping
   mapping[d]=((x-epoch).days,j)
 return mapping
@lru_cache(None)
def scheme(y0,y1):
 return layout([d for y in range(y0-1,y1+2) for d in events(y)])
def tag(days,shift):
 times=sorted(set(map(int,days)))
 if not times:return np.empty((0,3),'<i8')
 years=[(epoch+(t-shift)*day).year for t in (times[0],times[-1])]
 m=scheme(*years)
 return np.asarray([[d,*m.get(d-shift,(0,0))] for d in times],dtype='<i8')
def counts(t,k):
 val=np.take(forms[k],t[:,2])
 def dates(b):return int(b.sum()),len(np.unique(t[b,1]))
 a,b=dates(val>0);c,d=dates(val<0)
 return dict(bg=int((t[:,2]==0).sum()),plus=a,ph=b,minus=c,mh=d)
def enough(rec,k):return rec['bg']>0 and min(rec['plus'],rec['ph'])>=2 and (k=='L' or min(rec['minus'],rec['mh'])>=2)
def split(cal,s,h,cut):
 train=[x[x<cut][h:] for x in cal]
 after=[x[(x>=s.min())&(x<=s.max())][h:] for x in cal]
 return min(map(len,train)),min(map(len,after)),sum(map(len,after)),np.unique(np.concatenate(train)),np.unique(np.concatenate(after))
def summary(cal,s,h,cut,xp):
 train,personal,n,u,v=split(cal,s,h,cut)
 for shift in (0,-7,7):
  prev=tag(u,shift);cur=tag(v,shift)
  sha=hashlib.sha256(cur.tobytes()).hexdigest()
  for form in forms:
   a=counts(cur,form);b=counts(prev,form)
   ok=int(train>=22 and personal>0 and enough(a,form) and enough(b,form))
   yield dict(h=h,shift=shift,form=form,train=train,personal=personal,n=n,dates=len(v),xp=xp,sha256=sha,**a,**{'old'+k:z for k,z in b.items()},ready=ok,joint=ok*xp)
