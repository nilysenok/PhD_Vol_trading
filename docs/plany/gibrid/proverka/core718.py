from core716 import *
def classify(r,p,q,h):
 known=(h>0)&(r>=0)&(p>=0)&(q>=0)
 S=np.where(q<=p,0,1+(2*q>h).astype(int)+(2*p>h))
 V=np.select([q<=4*p,q<=2*h,2*p<=h],[0,1,2],3)
 pos=known&(q>2*p);neg=known&(p>2*q)
 assert not (pos&neg).any()
 old=(r>h).astype(int)-(4*r<h)
 new=pos.astype(int)-neg
 both=(pos.any(1)&neg.any(1))[:,None]
 A=np.select([~both|(new==0),old==0,new==old],[0,3,1],2)
 assert not (known&(V>0)&(S==0)).any()
 assert not (known&(V==1)&(2*p>=h)).any()
 return np.where(known[:,:,None],np.stack((S,V,A),2),4).astype('u1')
def morning(ax,s):
 d=np.unique(np.concatenate([t for t,y in ax]+[s]))
 q,m=lookup(ax,d)
 t=d.searchsorted(s);assert (t>0).all()
 return present(ax,s)[:,:,1:],q[t-1],m[t]
def tables(codes):
 unknown=codes[:,:,0]==4
 assert codes.shape[1:]==(16,3) and np.all((codes==4)==unknown[:,:,None])
 active=(codes>0)&(codes<4)
 freq=np.bincount((active*np.array([4,2,1])).sum(2).ravel(),minlength=8)
 assert freq.sum()==16*len(codes) and freq[2]==freq[3]==0
 return dict(pairs=len(codes),full=(~unknown.any(1)).sum(),partial=unknown.any(1).sum(),unknown=unknown.sum(),sha256=digest(codes),**{f'f{i}':z for i,z in enumerate(freq)})
def describe(x,c):
 n=np.bincount(x,minlength=3)
 f=np.bincount((5*x[:,None]+c).ravel(),minlength=15).reshape(3,5)
 np.testing.assert_equal(f.sum(1),16*n)
 out=dict(pairs=len(x),**{f'x{j}':v for j,v in enumerate(n)},**{f'x{i}c{j}':f[i,j] for i,j in np.ndindex(3,5)})
 a,b=map(int,n[:2])
 for key,z in [('d',f[:,2]-f[:,1]),('e',f[:,1:4].sum(1))]:
  num=int(z[1])*a-int(z[0])*b
  out[key]=num/(16*a*b) if a*b else None
  out[key+'sign']=(num>0)-(num<0) if a*b else None
 out['width']=(f[0,4]*b+f[1,4]*a)/(16*a*b) if a*b else None
 return out
def run(ax,year,br):
 s=np.unique(np.concatenate([d for d,y in ax]));s=s[s>=np.datetime64('2015-01-01')]
 X,R,M=morning(ax,s)
 for j,(d,y) in enumerate(ax):
  alter=list(ax);alter[j]=(d,np.where(np.isfinite(y),0.,y))
  np.testing.assert_equal(present(alter,s)[:,j,1:],X[:,j])
 log=[];rows=[];support=[];gates=[]
 periods=[('past',b) for b in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]]+[('year',pd.Period(y,freq='Y')) for y in range(2015,year+1)]
 for kind,b in periods:
  cut=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')+1
  now=np.flatnonzero((s>=cut)&(s<end))
  for j in now[[0,-1]]:
   sub=[(t[t<s[j]],y[t<s[j]]) for t,y in ax]
   for old,short in zip((X,R,M),morning(sub,s[[j]])):np.testing.assert_equal(old[[j]],short)
  past=kind=='past'
  u=s[s<cut] if past else s[now]
  for h,pos,i,v,mask,fields,old,new in label_times(ax,u,cut if past else end):
   key=dict(branch=br,block=str(b),h=h)
   ix=s.searchsorted(u[pos])
   keep=np.arange(17)[None,:]!=i[:,None]
   r,p,q,m=(a[keep].reshape(len(i),16) for a in [R[ix],old,new,M[ix]])
   C=classify(r,p,q,m)
   for j,name in enumerate(NAMES):
    log.append(dict(**key,kind=kind,ticker=name,**tables(C[i==j])))
   for k,ch in enumerate(CH):
    x=X[ix,i,k];z=C[:,:,k]
    good=(x<2)&(z<4).any(1)
    hdr=dict(**key,channel=ch)
    if past:
     orig=len(np.unique(pos[good]));pool=len(np.unique(v[good]))
     margins={f'x{t}':len(np.unique(v[good&(x==t)])) for t in (0,1)}
     margins.update({f'c{t}':len(np.unique(v[good&(z==t).any(1)])) for t in range(4)})
     enough=min(orig,pool)>=22 and min(margins.values())>=2
    for j,name in enumerate(NAMES):
     who=i==j
     rows.append(dict(**hdr,kind=kind,ticker=name,**describe(x[who],z[who])))
     if past:
      count=(X[now,j,k]<2).sum();n=good[who].sum()
      support.append(dict(**hdr,ticker=name,pairs=n,usable=count,origins=orig,pooled=pool,**margins,active=int(enough and count>0 and n>0)))
 for (h,ch),g in pd.DataFrame(support).groupby(['h','channel']):
  m=g.groupby('block',sort=False).active.min().values
  wins=m[:-1].sum();n=len(m)-1
  gates.append(dict(branch=br,h=h,channel=ch,n=n,wins=wins,outer=m[-1],passed=int(m[-1] and 4*wins>=3*n)))
 return dict(masks=log,rows=rows,support=support,gate=gates)
