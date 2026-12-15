from core792 import *
from math import gcd
from itertools import combinations
def orient(p):
 x,y=map(F,p)
 a=x.numerator*y.denominator;b=y.numerator*x.denominator
 g=gcd(a,b)
 return (a//g,b//g) if g else zero
def nets(ms):
 dates=set().union(*(q for q,n in ms))
 dates=[None]+sorted(dates-{None})
 ai=[[q.get(t,q[None]) for t in dates] for q,n in ms]
 s=[(sum(a for a,b in v),sum(b for a,b in v)) for v in zip(*ai)]
 little=[[sub(a,b) for a,b in zip(s,row)] for row in ai]
 g=hull(s)
 pairs=[[] for _ in ms]
 for j,k in combinations(range(len(ms)),2):
  qq=hull(sub(a,b) for a,b in zip(little[j],ai[k]))
  pairs[j].extend(qq);pairs[k].extend(qq)
 for j,row in enumerate(little):
  h=hull(row)
  yield dict(S=g,L=h,F=[row[0]],B=hull(h+pairs[j]))
def check(g,count,q,n,r2):
 p,d=closest(g)
 w=orient(p);r=min(dot(a,w) for a in q.values())
 norm=dot(w,w)
 source=int(2*d>count*count)
 receiver=int(r>0 and 2*r*r>n*n*norm)
 if r>0:assert r2>0 and norm>0
 share=F(r*r,norm*r2) if r>0 else F(0)
 assert 0<=share<=1
 return dict(n=n,vertices=len(g),w1=w[0],w2=w[1],r=r,num=d.numerator,den=d.denominator,source=source,receiver=receiver,transfer=source*receiver,share_num=share.numerator,share_den=share.denominator),d
def donors(ms):
 whole=sum(n for q,n in ms)
 cnt=0;rows=[]
 for gs,(q,n) in zip(nets(ms),ms):
  g=hull(q.values());_,r2=closest(g)
  cnt+=r2>0
  row={};norm={}
  for k,b in gs.items():
   row[k],norm[k]=check(b,whole if k=='S' else whole-n,q,n,r2)
  assert norm['B']<=norm['L']<=norm['F']
  rows.append(row)
 out={};yes={k:{i for i,v in enumerate(rows) if v[k]['transfer']} for k in 'SLFB'}
 for k in yes:
  rec=[v[k] for v in rows]
  share=sum(F(a['share_num'],a['share_den']) for a in rec)
  out[k]=dict(ready=sum(a['n']>=22 for a in rec),personal=cnt,nonzero=sum(a['num']>0 for a in rec),conflicts=sum(a['r']<0 for a in rec),transfer=len(yes[k]),share_num=share.numerator,share_den=share.denominator,lostS=len(yes['S']-yes[k]),addedS=len(yes[k]-yes['S']),lostL=len(yes['L']-yes[k]),addedL=len(yes[k]-yes['L']))
 return rows,out
