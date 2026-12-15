from core711 import *
from math import fsum
from fractions import Fraction
def snapshot(ax,s):
 d=np.unique(np.concatenate([t for t,y in ax]+[s]))
 j=d.searchsorted(s);q,m1=lookup(ax,d)
 m=np.full((len(s),2,17),-1,dtype='i8')
 windows=np.full((len(s),2,17,22),-1,dtype='i4')
 for i,(ds,y) in enumerate(ax):
  a=np.where(np.isfinite(y)&(y>=0),np.rint(y*1.e12),-1).astype('i8')
  k=np.searchsorted(ds,s)
  for t in (0,1):
   idx=k[:,None]-23-22*t+np.arange(22)
   ok=np.where(idx[:,0]>=0)[0]
   if len(ok):
    seq=idx[ok];tmp=a[seq]
    windows[ok,t,i]=d.searchsorted(ds[seq])
    part=np.partition(tmp,[10,11],axis=1)
    m[ok,t,i]=np.where(tmp.min(1)>=0,part[:,10]+part[:,11],-1)
   if t:
    assert np.all(windows[ok,1,i,-1]<windows[ok,0,i,0])
 np.testing.assert_equal(m[:,0],m1[j])
 assert (j>0).all()
 def classify(u):return event(np.repeat(q[j-1],17,0),np.repeat(u,17,0),np.tile(np.arange(17),len(j))).reshape(len(j),17,4)
 X=np.stack([classify(m[:,i])[:,:,1:] for i in range(2)],axis=2)
 return d,q,m,windows,X
def geometry(m,windows):
 ok=(m>0).all(1);changed=ok&(m[:,0]!=m[:,1])
 dist=np.divide(abs(m[:,0]-m[:,1]),m.sum(1),out=np.zeros(ok.shape),where=ok)
 leave=lambda a:a.sum(1)[:,None]-a
 a=leave(ok);b=leave(changed)
 overlap=np.zeros(ok.shape,int)
 for k,r in enumerate(ok):
  if not r.any():continue
  # Bitsets on exact union positions, once per date and eligible donor.
  masks=[]
  for t in (0,1):
   bits=[sum(1<<int(j) for j in win) if good else 0 for good,win in zip(r,windows[k,t])]
   uni=[0]
   for val in bits:uni.append(uni[-1]|val)
   right=0;ans=[]
   for ix in range(16,-1,-1):
    ans.append(uni[ix]|right);right|=bits[ix]
   masks.append(ans[::-1])
  overlap[k]=[bin(x&y).count('1') for x,y in zip(*masks)]
 return np.stack((a,b,overlap),-1).astype('<u2'),leave(dist)
def moments(y):
 n=len(y);out={}
 if not n:
  return {k:None for k in 'c11 c12 c21 c22 g11 g12 g21 g22 diag cross gap sign_cross sign_gap'.split()}
 y=y.astype('i8')
 T=[]
 for i in range(2):
  for j in range(2):
   x=y[:,i];z=y[:,j+2];a,b=int(x.sum()),int(z.sum())
   t=n*int((x*z).sum())-a*b;T.append(t)
   out[f'c{i+1}{j+1}']=t/(n*n)
   gain=t*t/(n*n*a*(n-a)) if a*(n-a) else 0.
   out[f'g{i+1}{j+1}']=gain
   red=sum((int(z[x==v].sum())**2/int((x==v).sum())) for v in (0,1) if (x==v).any())/n-(b/n)**2
   assert abs(red-gain)<1.e-12
 diag=T[0]+T[3];cross=T[1]+T[2];gap=diag-cross
 dx=y[:,0]-y[:,1];dz=y[:,2]-y[:,3]
 assert gap==n*int((dx*dz).sum())-int(dx.sum())*int(dz.sum())
 return dict(**out,diag=diag/(2*n*n),cross=cross/(2*n*n),gap=gap/(2*n*n),sign_cross=int(cross>0)-int(cross<0),sign_gap=int(gap>0)-int(gap<0))
def describe4(y):
 a,b,c,d=y.T
 good=(y<2).all(1)
 z=y[good]
 bins=np.bincount((z*np.array([8,4,2,1])).sum(1),minlength=16)
 dx=z[:,0]!=z[:,1];dz=z[:,2]!=z[:,3]
 return dict(pairs=len(y),n11=((a<2)&(c<2)).sum(),n22=((b<2)&(d<2)).sum(),n=len(z),dx=dx.sum(),dz=dz.sum(),both=(dx&dz).sum(),**{f'f{i}':v for i,v in enumerate(bins)},sha256=digest(y),**moments(z))
def quartet(ax,s,cut,changed=False):
 sub=[(d[d<cut],y[d<cut]) for d,y in ax]
 d,q,m,_,X=snapshot(sub,s)
 cal=[t for t,y in sub]
 V=labels(s,cal,cut)
 for l,h in enumerate(H):
  pos,i=np.nonzero(~np.isnat(V[:,:,l]));u=V[pos,i,l]
  for k,days in enumerate(cal):
   ok=i==k
   np.testing.assert_equal(days[days.searchsorted(s[pos[ok]])+h],u[ok])
  assert np.all(u<cut)
  z=np.stack([event(q[d.searchsorted(u)],m[pos,j],i)[:,1:] for j in (0,1)],axis=1)
  if changed:
   for j in (0,1):
    alt=q[d.searchsorted(u)].copy()
    alt[np.arange(len(i)),i]=0
    np.testing.assert_equal(z[:,j],event(alt,m[pos,j],i)[:,1:])
  yield h,pos,i,u,np.concatenate((X[pos,i],z),axis=1)
def run(ax,year,br):
 s=np.unique(np.concatenate([d for d,y in ax]))
 s=s[s>=np.datetime64('2015-01-01')]
 d,q,m,w,X=snapshot(ax,s)
 np.testing.assert_equal(X[:,:,0],present(ax,s)[:,:,1:])
 geo,dist=geometry(m,w)
 for i,(t,y) in enumerate(ax):
  # Recompute excluded name's levels and observations independently.
  alt=list(ax);alt[i]=(t,np.where(np.isfinite(y),0.,y))
  aa=snapshot(alt,s)[-1]
  np.testing.assert_equal(aa[:,i],X[:,i])
 annual=[];rows=[];support=[];gates=[]
 for yr in range(2015,year+1):
  use=s.astype('datetime64[Y]').astype(int)+1970==yr
  for i,name in enumerate(NAMES):
   a=geo[use,i];n,changes,o=a.T
   annual.append(dict(branch=br,year=yr,ticker=name,requests=len(a),donors=n.sum(),full=(n==16).sum(),changes=changes.sum(),distance=fsum(dist[use,i]),overlap=(o>0).sum(),total=o.sum(),peak=o.max(),geo_sha=hashlib.sha256(a.tobytes()).hexdigest(),x_sha=digest(X[use,i])))
 periods=[('past',b) for b in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]]+[('year',pd.Period(y,freq='Y')) for y in range(2015,year+1)]
 for kind,b in periods:
  cut=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')+1
  now=np.flatnonzero((s>=cut)&(s<end))
  for j in now[[0,-1]]:
   sub=[(t[t<s[j]],y[t<s[j]]) for t,y in ax]
   _,_,hh,_,xx=snapshot(sub,s[[j]])
   np.testing.assert_equal(hh[0],m[j]);np.testing.assert_equal(xx[0],X[j])
  past=kind=='past'
  u=s[s<cut] if past else s[now]
  for h,pos,i,v,y in quartet(ax,u,cut if past else end,True):
   np.testing.assert_equal(y[:,:2],X[s.searchsorted(u[pos]),i])
   for k,ch in enumerate(CH):
    z=y[:,:,k];good=(z<2).all(1)
    hdr=dict(branch=br,block=str(b),h=h,channel=ch)
    if past:
     orig=len(np.unique(pos[good]));pool=len(np.unique(v[good]))
     margins={label+str(bi):len(np.unique(v[good&(z[:,j]==bi)])) for j,label in enumerate(['x1','x2','z1','z2']) for bi in (0,1)}
     enough=min(orig,pool)>=22 and min(margins.values())>=2
    for j,name in enumerate(NAMES):
     row=describe4(z[i==j]);rows.append(dict(**hdr,kind=kind,ticker=name,**row))
     if past:
      count=(X[now,j,:,k]<2).all(1).sum()
      support.append(dict(**hdr,ticker=name,pairs=row['n'],usable=count,origins=orig,pooled=pool,**margins,active=int(enough and count>0 and row['n']>0)))
 for (h,ch),g in pd.DataFrame(support).groupby(['h','channel']):
  m=g.groupby('block',sort=False).active.min().values
  wins=m[:-1].sum();n=len(m)-1
  gates.append(dict(branch=br,h=h,channel=ch,n=n,wins=wins,outer=m[-1],passed=int(m[-1] and 4*wins>=n*3)))
 return dict(annual=annual,rows=rows,support=support,gate=gates)
