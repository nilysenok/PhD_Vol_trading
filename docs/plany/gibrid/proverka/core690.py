from datetime import datetime,date,timedelta,timezone
from zoneinfo import ZoneInfo
from fractions import Fraction as F
from math import lcm
from collections import Counter
import csv
UTC=timezone.utc
MS=ZoneInfo('Europe/Moscow')
NY=ZoneInfo('America/New_York')
def morning(d):
 return datetime(d.year,d.month,d.day,9,tzinfo=MS).astimezone(UTC)
def unlock(snapshot):
 return datetime(snapshot.year,snapshot.month,snapshot.day,tzinfo=UTC)+timedelta(days=2)
def available(D,t):
 return sorted(k for k,(stamp,_) in D.items() if unlock(stamp)<t)
def quarter(d):return 4*d.year+(d.month-1)//3
def valid(t,y):return t<datetime(y,12,31,tzinfo=NY)
def active(D,end):
 by={quarter(k):k for k in D}
 assert len(by)==len(D)
 first={};ranges={}
 for i in range((end-date(2014,1,1)).days):
  d=date(2014,1,1)+timedelta(days=i)
  t=morning(d)
  live=available(D,t)
  if not live:continue
  k=live[-1]
  first.setdefault(k,set(live))
  p=by.get(quarter(k)-1)
  near=k.year in D[k][1] and valid(t,k.year)
  far=k.year+1 in D[k][1] and valid(t,k.year+1)
  for c,ok in zip('SVA',(near and far,near and p in first[k] and k.year in D[p][1],far)):
   if ok:ranges.setdefault((k,c),[]).append(d)
 return ranges
def stats(v):
 m=F(sum(v),len(v))
 q=[v[(j*len(v)-1)//4] for j in [1,2,3]]
 return m,sum((a-m)**2 for a in v)/len(v),q[2]-q[0],q[1],q[2]+q[0]-2*q[1]
def distance(a,b):
 def couple(reverse):
  x=Counter(a);y=Counter(b)
  rem=[F(x[t],len(a)) for t in sorted(x)]
  val=0
  i=0
  for s in sorted(y,reverse=reverse):
   mass=F(y[s],len(b))
   while mass:
    r=min(rem[i],mass);val+=r*(sorted(x)[i]-s)**2
    mass-=r;rem[i]-=r
    if not rem[i]:i+=1
  assert i==len(rem)
  return val-(stats(a)[0]-stats(b)[0])**2
 n=lcm(len(a),len(b))
 X=[a[j*len(a)//n] for j in range(n)]
 Y=[b[j*len(b)//n] for j in range(n)]
 lo,hi=couple(False),couple(True)
 for h,target in ((Y,lo),(Y[::-1],hi)):
  delta=[u-v for u,v in zip(X,h)]
  assert target==F(sum(z*z for z in delta),n)-F(sum(delta),n)**2
 assert 0<=lo<=hi
 return lo,hi
def features(D,k,c,p,r):
 def draw(k,y):return sorted(x+r*(x%2) for x in D[k][1][y])
 if c=='S':
  x,y=draw(k,k.year),draw(k,k.year+1)
  l,h=distance(x,y)
  return l,h,stats(x)[:2]+stats(y)[:2]
 if c=='V':
  a,b=stats(draw(k,k.year)),stats(draw(p,k.year))
  return a[2]-b[2],'',(a[2],a[0]-b[0])
 a=stats(draw(k,k.year+1))
 return a[-1],'',a[2:4]
def rows(D,end):
 by={quarter(k):k for k in D}
 ans=[]
 for (k,c),dates in active(D,end).items():
  p=by[quarter(k)-1] if c=='V' else None
  z,h,C=features(D,k,c,p,0)
  a,b=[features(D,k,c,p,r)[0] for r in [-1,1]]
  cal=[int(quarter(k)%4==j) for j in range(4)]+[(unlock(D[k][0]).date()-k).days,int(k<date(2014,9,1))]
  event=dict(channel=c,release=k,previous=p,first=dates[0],last=dates[-1],days=len(dates),signal=z,low=a,high=b,upper=h)
  ans.append((event,list(C)+cal+[z],{k,p}-{None}))
 return ans
def rank(X):
 base={}
 for line in X:
  a=list(map(F,line))
  for j,u in enumerate(a):
   t=a[j]
   if not t:continue
   if j not in base:
    base[j]=[z/t for z in a];break
   a=[z-t*v for z,v in zip(a,base[j])]
 return len(base)
def sign(x):return int(x>0)-int(x<0)
def support(R,c,d):
 t=[(e,x,m) for e,x,m in R if e['channel']==c and e['first']<d]
 def ranks(X):return rank([a[:-1] for a in X]),rank(X)
 p,q=ranks([x for e,x,m in t])
 ids=set().union(*(m for e,x,m in t))
 bad=sum(ranks([x for e,x,m in t if k not in m])!=(p,p+1) for k in ids)
 cross=sum(len(set(k.year for k in m))==2 for e,x,m in t)
 a=dict(n=len(t),p=p,q=q,distinct=len(set(e['signal'] for e,x,m in t)),deleted=len(ids),fail=bad,cross=cross,active=len(t)>=p+2 and q==p+1 and not bad and (c!='V' or cross>=2))
 for j in ('low','high'):
  a[j+'_changes']=sum(sign(e[j])!=sign(e['signal']) for e,x,m in t)
  a[j+'_distinct']=len(set(e[j] for e,x,m in t))
 return a
def pipeline(D):
 events=[];report=[]
 for label,y in [('full',2016),('T2019',2018)]:
  end=date(y+1,1,1)
  subset={k:D[k] for k in available(D,morning(end-timedelta(days=1)))}
  R=rows(subset,end)
  events.extend(dict(branch=label,**e) for e,x,m in R)
  cuts=[(str(u)+'Q'+str(j+1),date(u,1+3*j,1)) for u in range(2015,y) for j in range(4)]+[(str(y),date(y,1,1))]
  for b,d in cuts:
   old={k:subset[k] for k in available(subset,morning(d-timedelta(days=1)))}
   short=rows(old,d)
   partial=rows(subset,d)
   assert short==partial
   for c in 'SVA':
    check=support(short,c,d)
    assert check==support(R,c,d)
    report.append(dict(branch=label,block=b,channel=c,**check))
 return events,report
