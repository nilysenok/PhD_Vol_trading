from core704 import *
R='000 C00 0P0 00M CP0 C0M 0PM CPM B00 CB0 CBM CMM CPP CMP CPL CPD CCC PPP MMM BBB ZZZ JJJ'.split()
RULES=['B','XP','T','P','OR']+R
COLS='Z'+FLAGS+'J'
FAM={'S':'C00','V':'CP0','A':'CPM'}
COMMON=RULES[:5]+['000','CCC','PPP','MMM','BBB','ZZZ','JJJ']
AGAINST={'S':COMMON+['B00'],'V':COMMON+['C00','0P0','CB0','CMM'],'A':[x for x in RULES if x!='CPM']}
def eq(a,b):
 np.testing.assert_allclose(a,b,rtol=1.e-11,atol=1.e-11)
def atoms(y,q,xp):
 assert np.isfinite(y).all() and (y>=0).all() and (q>0).all() and (xp>0).all()
 u=y/(y+4*q);r=y/xp
 z=np.column_stack(((1-u)**2,2*u*(1-u),u*u))*r[:,None]
 assert np.isfinite(z).all() and (z>=0).all()
 eq(z.sum(1),r)
 return np.column_stack((z,r))
def code(f):
 j=(4*f[:,1]+2*f[:,2]+f[:,3])
 return np.column_stack((f,j))
def sample(days,ax,cut,snap,xp):
 idx,q,f,bands=snap
 t={}
 for i,(ds,y) in enumerate(ax):
  for m,h in enumerate(H):
   use=np.flatnonzero((ds[h:]<cut)&(ds[:-h]>=np.datetime64('2015-01-01')))
   if NAMES[i]=='IRAO':use=use[ds[use+h]!=BAD]
   loc=days.searchsorted(ds[use])
   ok=f[loc,i,m,0]>0
   k=use[ok];rows=loc[ok];v=ds[k+h]
   assert np.array_equal(idx[rows,i],k) and np.array_equal(days[rows],ds[k])
   data=atoms(y[k+h],q[rows,i,m],xp[rows,i,m])
   t[i,h]=Sample(v,code(f[rows,i,m,1:]),data)
 return t
def adequate(a,p):
 n=len(np.unique(p.v))
 v=[len(np.unique(p.v[x>0])) for x in p.z[:,:3].T]
 return n,v,len(a.v)>0 and n>=22 and min(v)>=2
def estimate(a,p):
 assert adequate(a,p)[2]
 d=p.z.mean(0)
 assert (d>0).all()
 bank={}
 for j,ch in enumerate('0'+COLS):
  size=1 if ch=='0' else 8 if ch=='J' else 2
  val=np.zeros(4)
  for state in range(size):
   keep=np.ones(len(a.v),bool) if not j else a.f[:,j-1]==state
   n=int(keep.sum());m=22/size
   r=(a.z[keep].sum(0)+m*d)/(n+m) if n else d.copy()
   eq(r[:3].sum(),r[3])
   assert (r>0).all() and np.isfinite(r).all()
   val+=(n+m)*r
   bank[ch,state]=n,len(np.unique(a.v[keep])),r
  eq(val/(22+len(a.v)),bank['0',0][2])
 assert len(bank)==23
 return bank
def deliver(xp,f,bank):
 out=np.tile(xp[:,None],(1,len(R)))
 if bank is None:return out
 ok=f[:,0]==1
 x=code(f[ok,1:])
 index={'0':np.tile(bank['0',0][2],(len(x),1))}
 for j,ch in enumerate(COLS):
  index[ch]=np.stack([bank[ch,k][2] for k in range(8 if ch=='J' else 2)])[x[:,j]]
 for k,r in enumerate(R):
  factor=sum(index[ch][:,l] for l,ch in enumerate(r))
  if len(set(r))==1:eq(factor,index[r[0]][:,3])
  out[ok,k]=xp[ok]*factor
 assert (out>0).all() and np.isfinite(out).all()
 return out
def verdict(label,table,names):
 cand=FAM[label]
 tests=np.array([table[rule]-table[cand]>1.e-10 for rule in AGAINST[label]])
 flags=tests.all(axis=0)
 wins=int(flags[:-1].sum())
 return dict(wins=wins,outer=bool(flags[-1]),names=names,passed=bool(flags[-1] and names>=9 and 4*wins>=3*(len(flags)-1)))
def block(meta,train,x,prices=None):
 rows=[];cells=[];mass=[];offers={}
 for m,h in enumerate(H):
  for i,ticker in enumerate(NAMES):
   a=train[i,h];parent=others(train,i,h)
   n,v,ready=adequate(a,parent)
   f=x[:,i,m];good=f[:,0]>0
   key=dict(**meta,h=h,ticker=ticker)
   rows.append(dict(**key,n=len(a.v),dates=len(np.unique(a.v)),parent_n=len(parent.v),parent_dates=n,
    positive=min(v),ready=int(ready),requests=len(f),usable=int(good.sum()),states=len(np.unique(f[good,1:],axis=0)),active=int(ready and good.any())))
   bank=estimate(a,parent) if ready else None
   if prices is not None:offers[h,i]=deliver(prices[:,i,m],f,bank)
   if bank is not None:
    for (flag,state),(cnt,dates,r) in bank.items():
     cells.append(dict(**key,flag=flag,state=state,n=cnt,dates=dates,m0=r[0],m1=r[1],m2=r[2]))
   if 'Q' not in meta['block']:
    for j,z in enumerate(a.z[:,:3].T):
     total=fsum(z)
     peak=max(z)/total if total else None
     effective=total**2/fsum(z*z) if total else None
     mass.append(dict(**key,j=j,peak=peak,effective=effective))
 return rows,cells,mass,offers
