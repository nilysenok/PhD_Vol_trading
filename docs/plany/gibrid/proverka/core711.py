from core687 import NAMES,H,labels,np,BAD
import pandas as pd,hashlib
CH='SVA'
def digest(m):return hashlib.sha256(np.asarray(m,dtype='u1',order='C').tobytes()).hexdigest()
def lookup(axis,d):
 q=np.full((len(d),17),-1,dtype='i8')
 scale=q.copy()
 for i,(ds,y) in enumerate(axis):
  a=np.where(np.isfinite(y)&(y>=0),np.rint(y*1.e12),-1).astype('i8')
  q[d.searchsorted(ds),i]=a
  if len(a)<23:continue
  block=np.lib.stride_tricks.sliding_window_view(a,22)
  k=ds.searchsorted(d)-23
  j=np.flatnonzero(k>=0)
  clean=np.sort(block[k[j]],axis=1)
  scale[j,i]=np.where(clean[:,0]>=0,clean[:,10]+clean[:,11],-1)
 return q,scale
def event(q,h,ids):
 ok=(q>=0)&(h>0)&(ids[:,None]!=np.arange(17))
 n=16-ok.sum(1)
 majority=(ok&(2*q>h)).sum(1)
 extreme=np.any(ok&(q>2*h),1)
 large=np.any(ok&(q>h),1)
 small=np.any(ok&(4*q<h),1)
 left=np.stack([majority>=8,extreme,large&small],1)
 right=np.stack([majority+n>=8,extreme|(n>0),large.astype(int)+small+n>=2],1)
 assert not (left&~right).any()
 return np.column_stack((n,np.where(left==right,left.astype('u1'),2))).astype('u1')
def present(axis,days):
 d=np.unique(np.concatenate([t for t,y in axis]+[days]))
 q,m=lookup(axis,d)
 t=d.searchsorted(days)
 assert (t>0).all()
 return event(np.repeat(q[t-1],17,0),np.repeat(m[t],17,0),np.tile(np.arange(17),len(t))).reshape(len(t),17,4)
def intervals(matrix):
 out={};a,b=matrix[:2];na,nb=int(a.sum()),int(b.sum())
 for j,row,n in [(0,a,na),(1,b,nb)]:
  out[f'lo{j}']=row[1]/n if n else None
  out[f'hi{j}']=(row[1]+row[2])/n if n else None
 if na*nb:
  low=int(b[1])*na-int(a[1]+a[2])*nb
  high=int(b[1]+b[2])*na-int(a[1])*nb
  return dict(**out,lower=low/(na*nb),upper=high/(na*nb),sign=int(low>0)-int(high<0))
 return dict(**out,lower=None,upper=None,sign=None)
def describe(x,z,j,ds):
 col=np.column_stack([x[:,0],x[:,j],z[:,0],z[:,j]])
 mat=np.bincount(3*col[:,1]+col[:,3],minlength=9).reshape(3,3)
 r=dict(pairs=len(x),dates=len(np.unique(ds)),partial=(z[:,0]>0).sum(),resolved=((z[:,0]>0)&(z[:,j]!=2)).sum())
 r.update({f'z{k}':m for k,m in enumerate(mat.sum(0))})
 r.update({f'c{k}{l}':mat[k,l] for k,l in np.ndindex(3,3)})
 return dict(**r,**intervals(mat),sha256=digest(col))
def sample(axis,y,br):
 days=np.unique(np.concatenate([t for t,r in axis]))
 days=days[days>=np.datetime64('2015-01-01')]
 X=present(axis,days);annual=[];rows=[];support=[];gates=[]
 periods=[*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
 for t in range(2015,y+1):
  use=days.astype('datetime64[Y]').astype(int)+1970==t
  for i,name in enumerate(NAMES):
   a=X[use,i]
   annual.append(dict(branch=br,year=t,ticker=name,requests=len(a),partial=(a[:,0]>0).sum(),**{ch+str(k):(a[:,j]==k).sum() for j,ch in enumerate(CH,1) for k in range(3)},sha256=digest(a)))
 def clip(c):return [(d[d<c],v[d<c]) for d,v in axis]
 seen={}
 for p in periods:
  cut=np.datetime64(p.start_time,'D')
  eligible=np.flatnonzero((days>=cut)&(days<=np.datetime64(p.end_time,'D')))
  for idx in eligible[[0,-1]]:
   np.testing.assert_equal(present(clip(days[idx]),days[[idx]])[0],X[idx])
  short=clip(cut);d=np.unique(np.concatenate([s for s,a in short]))
  q,m=lookup(short,d)
  hist=days[days<cut]
  np.testing.assert_equal(present(short,hist),X[:len(hist)])
  V=labels(hist,[s for s,a in short],cut)
  for l,h in enumerate(H):
   good=~np.isnat(V[:,:,l])
   pos,i=np.nonzero(good);s=hist[pos];v=V[pos,i,l]
   assert np.all((s<v)&(v<cut))
   z=event(q[d.searchsorted(v)],m[d.searchsorted(s)],i)
   x=X[pos,i]
   if h in seen:
    prev,Z=seen[h];ok=prev[0]
    np.testing.assert_equal(V[:len(ok),:,l][ok],prev[1]);np.testing.assert_equal(z[ok[pos.clip(max=max(0,len(ok)-1)),i]&(pos<len(ok))] if len(ok) else z[:0],Z)
   seen[h]=((good,v),z)
   for j,ch in enumerate(CH,1):
    key=dict(branch=br,block=str(p),h=h,channel=ch)
    for k,name in enumerate(NAMES):
     a=i==k;rows.append(dict(**key,ticker=name,**describe(x[a],z[a],j,v[a])))
    for mode in ('bounds','complete'):
     avail=(x[:,j]!=2)&(z[:,j]!=2);live=X[eligible,:,j]!=2
     if mode=='complete':
      avail&=(x[:,0]==0)&(z[:,0]==0)
      live&=X[eligible,:,0]==0
     origins=len(np.unique(s[avail]));pooled=len(np.unique(v[avail]))
     counts={prefix+str(k):len(np.unique(v[avail&(arr[:,j]==k)])) for prefix,arr in [('x',x),('z',z)] for k in (0,1)}
     enough=min(origins,pooled)>=22 and min(counts.values())>=2
     for k,name in enumerate(NAMES):
      n=(avail&(i==k)).sum();u=live[:,k].sum()
      support.append(dict(**key,ticker=name,mode=mode,pairs=n,usable=u,origins=origins,pooled=pooled,**counts,active=int(enough and n>0 and u>0)))
 f=pd.DataFrame(support)
 for (h,ch,mode),g in f.groupby(['h','channel','mode']):
  a=g.groupby('block').active.min().reindex(list(map(str,periods))).to_numpy()
  n=len(a)-1;wins=sum(a[:-1])
  gates.append(dict(channel=ch,mode=mode,branch=br,h=h,n=n,wins=wins,outer=a[-1],passed=int(a[-1] and 4*wins>=3*n)))
 return dict(annual=annual,rows=rows,support=support,gate=gates)
