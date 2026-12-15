from core789 import F,np,NAMES,BAD,matrix,daily,prices,unit
from math762 import H,label
from collections import defaultdict
channels='UAEGI'
def measurements(ds,t,x,y,name):
 z=prices(ds,t,x);a=matrix(ds,t,x,y,name)
 info=[]
 for j,(active,m,R,C) in enumerate(a.tolist()):
  if not active:info.append(None);continue
  L=sum(q for q,r in z[j-22:j]);row=z[j][1]
  p=2*sum(u*v for u,v in zip(row,row[1:]) if u is not None and v is not None)
  assert round(F(22*p*unit,L))==C and L>0
  info.append((L,m,R,C,p))
 return a,info
def measure(row,d,s,f):
 L,m,R,C,p=row
 exact=F(float(f))
 return p,C,L,exact,(m,R>unit,22*10**20*exact>L,s-d>np.timedelta64(1,'D'))
def response(row,d,s,t,f,y):
 assert d<s<t and y>0
 p,C,L,exact,state=measure(row,d,s,f)
 u=F(float(y))
 Y0=round(10**12*u);A0=round(unit*22*10**20*u/L);E0=round(unit*(u/exact-1))
 return d,t,state,((p,Y0),(C,A0),(C,E0),(C,E0-A0),(C,E0))
def new():return [0,0,0,0]
def add(q,x,y):
 q[0]+=1;q[1]+=x;q[2]+=y;q[3]+=x*y
def total(q):
 n,x,y,xy=q
 return n*xy-x*y
def numer(rows,k):
 group=defaultdict(new);hits=defaultdict(new)
 for d,t,state,vals in rows:
  x,y=vals[k]
  key=state if k==4 else ()
  add(group[key],x,y)
  for day in d,t:add(hits[key,day],x,y)
 influence=defaultdict(int)
 for (key,day),z in hits.items():
  g=group[key]
  influence[day]+=total(g)-total([x-y for x,y in zip(g,z)])
 return sum(n*(n-1)//2 for n,*_ in group.values()),sum(map(total,group.values())),dict(influence)
def person(rows):
 res=[numer(rows,k) for k in range(5)]
 assert res[1][1]+res[3][1]==res[2][1]
 assert all(val+res[3][2][day]==res[2][2][day] for day,val in res[1][2].items())
 return res
def panel(counts,items):
 ready=int(min(counts)>=22 and min(item[0] for item in items)>=22 and len(items)==17)
 pairs=sum(x for x,_,_ in items)
 z=[u for _,u,_ in items]
 D=sum(z);pos=sum(x>0 for x in z);neg=sum(x<0 for x in z)
 missing=defaultdict(int)
 for _,_,d in items:
  for day,v in d.items():missing[day]+=v
 x={day:D-missing[day] for day in sorted(missing)}
 lo=min(x.values(),default=0);hi=max(x.values(),default=0)
 mn=D-max(z);mx=D-min(z)
 raw=ready*((D>0)-(D<0))
 stable=int(raw==1 and min(lo,mn)>0 and pos>=9)-int(raw==-1 and max(hi,mx)<0 and neg>=9)
 return dict(pairs=pairs,D=D,min_day=lo,max_day=hi,first_min=str(min(x,key=x.get)) if x else '',first_max=str(max(x,key=x.get)) if x else '',min_name=mn,max_name=mx,pos=pos,neg=neg,ready=ready,raw=raw,stable=stable),x
