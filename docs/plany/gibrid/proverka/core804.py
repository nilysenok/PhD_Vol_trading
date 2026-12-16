from core746 import label
from core592 import H,base,NAMES,np
from itertools import combinations
from math import fsum
from core803 import table
def mass(x):
 if not x.any():return (0.,0.,0.)
 y=x/x.max()
 def eff(a):
  if not a.any():return 0.
  v=a/a.max()
  return np.square(v.sum())/np.square(v).sum()
 return 1/y.sum(),eff(y),eff(np.delete(y,y.argmax()))
def moment(z):
 n=len(z);p=z/(1+z)
 m=fsum(p)/n if n else 0.
 assert 0<=m<1 and np.isfinite(z).all() and (z>0).all()
 u=(p-m)**2*(1+z)/(1-m)**2
 if n and z.min()==z.max():u.fill(0.)
 lo=u*(p<m);hi=u*(p>m)
 mm,em,lm=mass(lo);mp,ep,lp=mass(hi)
 L=m/(1-m);a=fsum(lo)/max(1,n);b=fsum(hi)/max(1,n)
 mean=fsum(z)/max(1,n)
 assert abs(L+a+b-mean)<=1e-11*max(1,mean)
 return dict(n=n,m=m,H=L,minus=a,plus=b,max_m=mm,max_p=mp,eff_m=em,eff_p=ep,left_m=lm,left_p=lp,ok=int(n>=22 and min(em,ep,lm,lp)>=2-1e-12)),hi
def pair(a,b):
 sel=np.isfinite(a)&np.isfinite(b)
 x=a[sel];y=b[sel];n=len(x)
 empty=dict(n=n,ok=0,before=0.,after=0.)
 if n<22 or not x.any() or not y.any():return empty
 def calc(a,b):return (a/a.sum())*(b/b.sum())
 prod=calc(x,y);idx=np.argmax(prod)
 X=np.delete(x,idx);Y=np.delete(y,idx)
 if not X.any() or not Y.any():return empty
 return dict(n=n,ok=1,before=prod.sum()-1/n,after=calc(X,Y).sum()-1/(n-1))
def inv(x,y):
 def signs(z):
  d=np.subtract.outer(z,z)
  return np.sign(d)*(abs(d)>1e-12)
 return int((signs(x)*signs(y)<0).sum()//2)
def part(s,F,h,raw):
 y,v,ok=label(raw,s,h)
 rows,ids=np.where(ok);u=(s[rows],ids,v[ok])
 assert (s[rows]<v[ok]).all() and (v[ok]<=s[-1]).all()
 B=F[:,:,0][ok];assert (B>0).all()
 b=(*u,y[ok]/B)
 return b,(*u,y[ok]/np.sqrt(B*F[:,:,1][ok])) if F.shape[2]>1 else None
def analyze(key,sources,c):
 people=[];pairs=[];tot={};wins={};order={};valid=True
 for name in 'GBU':
  _,vals=table(sources[name],c)
  mat=np.full_like(vals,np.nan)
  obs=[]
  for i,t in enumerate(NAMES):
   ok=np.isfinite(vals[:,i]);info,mat[ok,i]=moment(vals[ok,i])
   people.append(dict(**key,source=name,ticker=t,**info));obs.append(info)
  order[name]=[[r[a] for r in obs] for a in ('minus','plus')]
  tot[name]=sum(r['ok'] for r in obs)
  long=min(r['n'] for r in obs)>=22
  valid=valid and long;wins['J'+name]=long and tot[name]>=9
  if name=='G':
   for i,j in combinations(range(17),2):
    pairs.append(dict(**key,first=NAMES[i],second=NAMES[j],**pair(mat[:,i],mat[:,j])))
 for k,a,b in [('g','G','B'),('b','B','U')]:
  for idx,side in enumerate('mp'):
   tot[k+side]=inv(order[a][idx],order[b][idx]) if valid else -1
 wins['B']=valid and tot['gm']+tot['gp']>tot['bm']+tot['bp']
 tot['pairs']=sum(r['ok'] for r in pairs)
 tot['positive']=sum(r['before']>1e-12 for r in pairs)
 tot['stable']=sum(min(r['before'],r['after'])>1e-12 for r in pairs)
 wins['S']=tot['stable']>=69
 return people,pairs,dict(**key,**tot),dict(**key,**wins)
