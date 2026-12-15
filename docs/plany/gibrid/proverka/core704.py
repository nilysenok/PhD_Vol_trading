from core703 import *
from core687 import labels
from collections import namedtuple
R='000 C00 0P0 00M CP0 C0M 0PM CPM B00 CB0 CBM CMM CPP CMP CPL CPD ALL XI'.split()
Sample=namedtuple('Sample','v f z')
def contributions(y,q,xp):
 assert (q>0).all() and (xp>0).all() and (y>=0).all()
 event=y>4*q
 ratio=y/q
 return np.column_stack((~event,event,np.where(event,0.,ratio),np.where(event,ratio-4.,0.),y/xp))
def training(days,ax,cut,snap,xp):
 idx,q,f,bands=snap
 v=labels(days,[d for d,y in ax],cut)
 out={}
 for i,(ds,y) in enumerate(ax):
  for m,h in enumerate(H):
   rows=np.flatnonzero(~np.isnat(v[:,i,m]) & (f[:len(v),i,m,0]==1))
   d=v[rows,i,m];k=idx[rows,i]
   assert np.all(ds[k]==days[rows]) and np.all(ds[k+h]==d) and np.all(d<cut)
   z=contributions(y[k+h],q[rows,i,m],xp[rows,i,m])
   assert len(np.unique(d))==len(rows)
   out[i,h]=Sample(d,f[rows,i,m,1:],z)
 return out
def others(t,i,h):
 return Sample(*(np.concatenate([t[j,h][l] for j in range(17) if j!=i]) for l in range(3)))
def check_support(a,p):
 x=p.z[:,1]>0
 return len(a.v)>0 and len(np.unique(p.v))>=22 and min(len(np.unique(p.v[k])) for k in (x,~x))>=2 and p.z[:,2].sum()>0
def groups(a,parent):
 assert check_support(a,parent)
 mu=parent.z.sum(0)/len(parent.v)
 ans={}
 for k in range(128):
  F=np.array([(k>>j)&1 for j in range(7)])
  mask=(a.f==F)
  if F[1:].sum()==0:ans[('0',F[0])]=a.z[mask[:,0]].sum(0)+22*mu
  if F[4:].sum()==0:ans[('ALL',*F[:4])]=a.z[mask[:,:4].all(1)].sum(0)+(22/8)*mu
  for j,flag in enumerate(FLAGS,1):
   if F[1:].sum()==F[j]:
    ans[(flag,F[0],F[j])]=a.z[mask[:,0]&mask[:,j]].sum(0)+11*mu
 for z in range(2):
  for flag in FLAGS:np.testing.assert_allclose(ans[flag,z,0]+ans[flag,z,1],ans['0',z],rtol=1.e-11,atol=1.e-11)
  np.testing.assert_allclose(sum(r for key,r in ans.items() if key[:2]==('ALL',z)),ans['0',z],rtol=1.e-11,atol=1.e-11)
 return ans,mu
def rates(row):
 a,b,s,t,u=row;n=a+b
 c=s/a if a else np.nan
 p=b/n if n else np.nan
 m=t/b if b else np.nan
 if n:
  reconstruct=((1-p)*c if a else 0)+(p*(4+m) if b else 0)
  assert abs(reconstruct-(s+4*b+t)/n)<1.e-11*(1+abs(reconstruct))
 return np.array([c,p,m,u/n if n else np.nan])
def evalrow(mdl,state):
 grid,mu=mdl
 z=state[0]
 d={'0':rates(grid['0',z]),'ALL':rates(grid[('ALL',*state[:4])]),'parent':rates(mu)}
 for j,ch in enumerate(FLAGS,1):d[ch]=rates(grid[ch,z,state[j]])
 return d
def prediction(d,q,xp):
 ans={}
 for rule in R:
  if rule=='XI':ans[rule]=xp*d['0'][3];continue
  c,p,m=[d[g][i] for i,g in enumerate([rule]*3 if rule=='ALL' else rule)]
  ans[rule]=q*((1-p)*c+p*(4+m))
 c=d['C'][0];p=d['P'][1];b=d['0'][1];m=d['0'][2]
 assert abs((ans['CP0']-ans['C00'])/q-(4+m-c)*(p-b))<1.e-11
 assert abs((ans['CPM']-ans['CP0'])/q-p*(d['M'][2]-m))<1.e-11
 assert min(ans.values())>0 and all(map(isfinite,ans.values()))
 return ans
def count(x,mask=None):
 dates=x.v if mask is None else x.v[mask]
 z=x.z if mask is None else x.z[mask]
 result=dict(n=len(dates),dates=len(np.unique(dates)))
 for j in (0,1):
  part=dates[z[:,j]==1];result[f'n{j}']=len(part);result[f'd{j}']=len(np.unique(part))
 return result
def support(t,meta,mask):
 rows=[]
 for m,h in enumerate(H):
  for i,name in enumerate(NAMES):
   a=t[i,h];p=others(t,i,h)
   sum0=int(p.z[:,2].sum()>0);u=int(mask[:,i,m,0].sum())
   row=dict(**meta,h=h,ticker=name,**count(a),last=str(max(a.v)) if len(a.v) else '',
    **{'parent_'+k:v for k,v in count(p).items()},parent_last=str(max(p.v)) if len(p.v) else '',
    sum0_positive=sum0,requests=len(mask),usable=u,active=int(check_support(a,p) and u>0),reliable=0)
   for c,ch in enumerate(FLAGS,1):
    for j in (0,1):
     vals=count(a,a.f[:,c]==j)
     for key,val in vals.items():row[f'{ch}{j}_{key}']=val
   row['reliable']=int(min(row['M0_d1'],row['M1_d1'])>=2)
   rows.append(row)
 return rows
def gate(rows):
 result=[]
 for branch,n in [('full',4),('T2019',12)]:
  for h in H:
   blocks={}
   for r in rows:
    if r['branch']==branch and r['h']==h:blocks.setdefault(r['block'],[]).append(r['active'])
   assert len(blocks)==n+1 and all(len(v)==17 for v in blocks.values())
   wins=sum(all(v) for b,v in blocks.items() if 'Q' in b)
   ext=sum(all(v) for b,v in blocks.items() if 'Q' not in b)
   result.append(dict(branch=branch,h=h,n=n,wins=wins,outer=ext,passed=int(wins*4>=n*3 and ext)))
 return result
