"""K667, direct origin-by-origin traversal of observable spells."""
from core592 import BAD,NAMES
import numpy as np
from collections import Counter,defaultdict,namedtuple
from fractions import Fraction as F
import pandas as pd
E=namedtuple('E','name origin a l d reason')
ALL=NAMES+('ALL',)
def statuses(raw,limit):
 dates=np.unique(raw.date.to_numpy('datetime64[D]'))
 dates=dates[dates<limit]
 table=np.full((len(dates),17),-1)
 for i,t in enumerate(NAMES):
  sub=raw[raw.ticker==t].sort_values('date')
  d=sub.date.to_numpy('datetime64[D]')
  n=d.searchsorted(limit);d=d[:n];y=sub.rv.to_numpy(float)[:n]
  if n<23:continue
  assert (np.diff(d)>np.timedelta64(0,'D')).all()
  good=np.isfinite(y)&(y>0)&((d!=BAD)|(t!='IRAO'))
  q=np.rint(np.where(good,y,0.)*1.e12)
  assert max(q)<2**57
  rows=np.lib.stride_tricks.sliding_window_view(q.astype(np.int64),23)
  known=np.lib.stride_tricks.sliding_window_view(good,23).all(-1)
  table[dates.searchsorted(d[22:][known]),i]=(22*rows[known,-1]>rows[known,:22].sum(1))
 return dates,table
def starts(table):
 valid=(table>=0).all(1)
 B=(table.sum(1)[:,None]-table>=8)
 begin=np.zeros_like(B)
 begin[1:]=(valid[:-1]&valid[1:])[:,None]&~B[:-1]&B[1:]
 return valid,begin
def walk(x,renew,valid,T=44):
 l=0
 for k in range(1,T+1):
  if k>=len(x) or not valid[k]:
   return k-1,l,k-l if l else 0,'right' if k>=len(x) else 'gap'
  if renew[k]:return k,l,k-l if l else 0,'replace'
  if l and not x[k]:return k,l,k-l,'exit'
  if not l and x[k]:l=k
 return T,l,T-l+1 if l else 0,'end'
def decode(dates,table,T=44):
 valid,inits=starts(table);events=[];joint=Counter()
 for o,i in np.argwhere(inits):
  if table[o,i]:joint[NAMES[i]]+=1
  else:
   events.append(E(NAMES[i],int(o),*walk(table[o:,i],inits[o:,i],valid[o:],T)))
 return events,joint
def bounds(e,j,T=44):
 a,l,d=e.a,e.l,e.d
 unknown=e.reason in ('gap','right')
 if not l:
  m=int(unknown and j>a)
  return [0,m,0,m,0,m]
 start=int(j==l)
 covered=int(l<=j<l+d)
 if not unknown:
  w=F(covered,d)
  return [start,start,covered,covered,w,w]
 if j<l:return [0]*6
 if j>a:return [0,0,0,1,0,F(1,j-l+1)]
 return [start,start,1,1,F(1,T-l+1),F(1,d)]
def risk(events,T=44):
 buckets={(k,state):[] for k in range(1,T+1) for state in ('W','live')}
 for e in events:
  for k in range(1,e.a+1):
   state='live' if 0<e.l<k else 'W'
   label=e.reason if k==e.a and e.reason in ('exit','replace') else 'start' if k==e.l else 'stay'
   buckets[k,state].append((e.origin,label))
 return buckets
def hazards(buckets,equal=False,T=44):
 survival=F(1);total=F(0)
 for k in range(1,T+1):
  rows=buckets[k,'W']
  if rows:
   assert survival
   freq=Counter(o for o,y in rows)
   q=defaultdict(F)
   for o,y in rows:q[y]+=F(1,len(freq)*freq[o] if equal else len(rows))
   p,b,t=q['start'],q['replace'],q['stay']
   assert p+b+t==1
   alt=p/(1-b) if b<1 else None
   P=survival*p;B=survival*b
   survival*=t;total+=P+B
   assert total+survival==1
  else:
   p=b=t=alt=None
   if survival:survival=None
   P=B=survival
  yield k,p,b,t,alt,P,B,survival
def stats(events,j,buckets):
 origins=lambda x:len(set(x))
 at=lambda k:origins(o for o,_ in buckets[k,'W'])
 w=min(map(at,range(1,j+1)))
 response=origins(e.origin for e in events if e.l==j)
 occ=origins(e.origin for e in events if e.l and e.l<=j<e.l+e.d)
 bound=[float(F(sum(v),len(events))) for v in zip(*(bounds(e,j) for e in events))] if events else [None]*6
 return dict(n=len(events),minimum=w,starts=response,occupied=occ,ok=min(w,response,occ)>=2,
  **dict(zip(('start_lo','start_hi','live_lo','live_hi','unit_lo','unit_hi'),bound)))
