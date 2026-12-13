"""Independent card-derived48 mathematics. No production imports or data reader."""
import math
import numpy as np
SCALE=17/3
C02='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
S3H='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
SPECS={'G48A':([1,2],[0,1]),'G48B':([10,20],[3,5]),'G48C':([2,3],[10,20])}
class NeededUnitRefusal(ValueError):
 def __init__(self,kind,evidence):
  super().__init__(kind);self.kind=kind;self.evidence=evidence

def prices(values):
 out=np.asarray(values,np.float64)
 if out.ndim!=1 or not np.isfinite(out).all() or np.any(out<=0):raise ValueError('bad price')
 return out

def flags(values,shape):
 out=np.asarray(values)
 if out.shape!=shape or out.dtype.kind!='b':raise ValueError('strict actual bool flags')
 return out

def descriptors():
 rows=[]
 for suffix in ['+dv','']:
  for family,(xs,ys) in SPECS.items():
   for x in xs:
    for y in ys:
     token=f'mx60q50a{x}of3r{y}' if family=='G48A' else f'mc{x}r{y}b50' if family=='G48B' else f'sr{x}q{y}t5b50'
     name=C02.replace('+mf100e50','+'+token+'+mf100e50')
     if not suffix:name=name[:-3]
     rows.append((name,family,x,y,suffix))
 return rows

def native_book(held,mult,roster):
 h=np.asarray(held);m=np.asarray(mult,np.float64);r=np.asarray(roster)
 if h.ndim!=2:raise ValueError('book dimensions')
 flags(h,h.shape);flags(r,h.shape)
 if m.shape!=h.shape or not np.isfinite(m).all() or not np.isin(m,[.5,1.]).all():raise ValueError('book multiplier')
 if np.any(h&~r) or np.any(r.sum(axis=1)>3):raise ValueError('outside shared top3')
 n=np.zeros(h.shape,np.float64)
 for i in range(len(h)):
  k=int(h[i].sum())
  if k:n[i]=np.float64(min(17/k,8.5))*h[i]*m[i]
 return n

def affine(n1,n2,alpha):
 a,b=np.asarray(n1,np.float64),np.asarray(n2,np.float64)
 if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a<0)|np.any(b<0):raise ValueError('native books')
 if not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('alpha')
 if alpha==0:return a.copy()
 if alpha==1:return b.copy()
 difference=np.subtract(b,a,dtype=np.float64)
 weighted=np.multiply(np.float64(alpha),difference,dtype=np.float64)
 return np.add(a,weighted,dtype=np.float64)

def material(held,mult,roster,qualified,alpha,rotate):
 q=flags(qualified,np.asarray(held).shape);n1=native_book(held,mult,roster)
 n2=native_book(np.asarray(held)&q,mult,roster) if rotate else n1*q
 return n1,n2,affine(n1,n2,alpha)

def downside(returns,valid):
 r=np.asarray(returns,np.float64);v=flags(valid,r.shape)
 if not np.isfinite(r).all():raise ValueError('bad return')
 if not v.all():return None
 squares=r*r
 if not np.isfinite(squares).all():raise ValueError('nonfinite square')
 total=float(np.sum(squares));negative=float(np.sum(np.minimum(r,0)**2))
 if not np.isfinite([total,negative]).all():raise ValueError('nonfinite aggregate downside')
 if total==0:
  if np.any(r!=0):raise ValueError('nonzero returns but zero aggregate square')
  return .5
 return negative/total

def a_latch(raw,h4days,ddays,close,valid_pairs):
 on=flags(raw,(len(h4days),));days=np.asarray(ddays,dtype='datetime64[D]');c=prices(close)
 validity=flags(valid_pairs,(len(on),len(c)-1));last=False;q=False;out=[];why=[]
 for i,day in enumerate(np.asarray(h4days,dtype='datetime64[D]')):
  if on[i] and not last:
   stop=int(np.searchsorted(days,day,side='left'));start=stop-60
   if start<1:q=False;reason='history'
   else:
    rr=[math.log(c[j]/c[j-1]) for j in range(start,stop)]
    score=downside(rr,validity[i,start-1:stop-1]);q=score is not None and score<=.5;reason='unit' if score is None else 'accepted' if q else 'threshold'
  elif not on[i]:q=False;reason='flat'
  else:reason='latched'
  out.append(bool(on[i] and q));why.append(reason);last=bool(on[i])
 return np.asarray(out,bool),why

def ma_phase(close,l,r,level_valid=None):
 c=prices(close);n=len(c);length=l*r
 if l<1 or r<2:raise ValueError('MA lengths')
 valid=np.ones((n,n),bool) if level_valid is None else flags(level_valid,(n,n))
 state=False;raw=[];memory=[];why=[]
 for i in range(n):
  if i+1<length:reason='history'
  elif not valid[i,i-length+1:i+1].all():
   if state is True:raise NeededUnitRefusal('ma_exit_unknown',dict(index=i,held=True,used=list(range(i-length+1,i+1))))
   state=None;reason='unit'
  else:
   fast=float(np.mean(c[i-l+1:i+1]));slow=float(np.mean(c[i-length+1:i+1]))
   if not np.isfinite([fast,slow]).all():raise ValueError('nonfinite MA')
   fw=c[i-l+1:i+1];sw=c[i-length+1:i+1]
   if np.all(fw==fw[0]):fast=float(fw[0])
   if np.all(sw==sw[0]):slow=float(sw[0])
   if fast>slow:state=True;reason='long'
   elif fast<slow:state=False;reason='flat'
   else:reason='equal'
  raw.append(state is True);memory.append(state);why.append(reason)
 return dict(raw=np.asarray(raw,bool),memory=memory,reason=why)

def mf_snapshot(raw,prior_index_flag):
 raw=flags(raw,(len(raw),));good=flags(prior_index_flag,raw.shape);m=1.;out=[]
 for i,on in enumerate(raw):
  if on and (i==0 or not raw[i-1]):m=1. if good[i] else .5
  out.append(m)
 return np.asarray(out)

def finite_rsi(close,length,pair_valid=None):
 c=prices(close);v=np.ones(len(c)-1,bool) if pair_valid is None else flags(pair_valid,(len(c)-1,));out=[]
 for i in range(len(c)):
  if i<length or not v[i-length:i].all():out.append(None);continue
  rr=[math.log(c[j]/c[j-1]) for j in range(i-length+1,i+1)]
  if not np.isfinite(rr).all():raise ValueError('nonfinite RSI return')
  gains=sum(max(x,0.) for x in rr);losses=sum(max(-x,0.) for x in rr)
  out.append(50. if gains+losses==0 else 100*(gains/(gains+losses)))
 return out

def sma_entry_gate(close,index,valid_levels):
 c=prices(close);valid=flags(valid_levels,(len(c),))
 if index<199:return None
 if not valid[index-199:index+1].all():return None
 window=c[index-199:index+1];mean=float(np.mean(window))
 if not np.isfinite(mean):raise ValueError('nonfinite computed SMA200')
 if np.all(window==window[0]):mean=float(window[0])
 return bool(c[index]>mean)

def completed_daily(h4days,ddays):
 h=np.asarray(h4days,dtype='datetime64[D]');d=np.asarray(ddays,dtype='datetime64[D]')
 return np.searchsorted(d,h,side='left')-1

def rsi_phase(h4days,keys,daily_index,rsi,q,seat,entry_gate,index_good,unit_allow=None):
 days=np.asarray(h4days,dtype='datetime64[D]');keys=np.asarray(keys,np.int64);n=len(days)
 if len(keys)!=n or np.isnat(days).any() or np.any(np.diff(keys)<=0) or np.any(np.diff(days)<np.timedelta64(0,'D')):raise ValueError('own clocks')
 seats=flags(seat,(n,));good=flags(index_good,(n,));allow=np.ones(n,bool) if unit_allow is None else flags(unit_allow,(n,))
 k=np.asarray(daily_index,int)
 if k.shape!=(n,) or len(entry_gate)!=n:raise ValueError('phase metadata')
 if any(v is not None and (not isinstance(v,(bool,np.bool_))) for v in entry_gate):raise ValueError('entry flag type')
 if any(v is not None and (not np.isfinite(v) or not 0<=v<=100) for v in rsi):raise ValueError('RSI value')
 live=False;anchor=None;session=-1;seen=set();m=1.;raw=[];effect=[];mult=[];why=[];anchors=[]
 for i,key in enumerate(keys):
  first=i==0 or days[i]!=days[i-1]
  if first:session+=1
  j=int(k[i]);now=rsi[j] if j>=0 else None;previous=rsi[j-1] if j>0 else None
  crossing=first and now is not None and previous is not None and previous>=q and now<q
  fresh=crossing and j not in seen
  if crossing:seen.add(j)
  exited=False;reason='cash'
  if live:
   if not seats[i] or session-anchor>=5:live=False;exited=True;reason='known_exit'
   elif first:
    if now is None:raise NeededUnitRefusal('rsi_exit_unknown',dict(index=i,held=True,session=session,anchor=anchor,daily=j))
    if now>=50:live=False;exited=True;reason='RSI_exit'
    else:reason='hold'
   else:reason='hold'
  if not live and not exited and fresh:
   if seats[i] and entry_gate[i] is not None and bool(entry_gate[i]):live=True;anchor=session;m=1. if good[i] else .5;reason='entry'
   else:reason='discard'
  raw.append(live);effect.append(live and allow[i]);mult.append(m);why.append(reason);anchors.append(anchor)
 return dict(raw=np.asarray(raw,bool),effective=np.asarray(effect,bool),mult=np.asarray(mult),reason=why,anchor=anchors)

# Own47 money ancestor retained semantically; no producer48 imports or API.
def money(close,opening,state,div=None,cm=None,xc=None):
 c,o=prices(close),prices(opening);s=np.asarray(state,float)
 if not np.isfinite(s).all():raise ValueError('money position')
 s=s if cm is None else s*np.asarray(cm,float);p=np.zeros(len(s));pp=p.copy();g=p.copy();gn=p.copy();cost=p.copy();entry=p.copy()
 for i in range(1,len(s)):
  p[i]=s[i-1];pp[i]=s[i-2] if i>=2 else 0.
  if xc is not None:pp[i]*=1-xc[i-1]
  g[i]=p[i]*math.log(c[i]/c[i-1]);gn[i]=pp[i]*math.log(o[i]/c[i-1])+p[i]*math.log(c[i]/o[i])
  if div is not None:g[i]+=p[i]*math.log1p(div[i]/c[i]);gn[i]+=pp[i]*math.log1p(div[i]/o[i])
  cost[i]=.0005*abs(p[i]-p[i-1]);entry[i]=p[i] if p[i]>0 and p[i-1]==0 else 0.
 return dict(pos=p,g_close=g,g_next=gn,cost=cost,entries=entry,p=p,pp=pp)

def family_complete(names):
 present=set(names)
 return {f:all(n in present for n,g,*_ in descriptors() if g==f) for f in SPECS}

def neededness(kind,proof):
 if kind=='ma_exit_unknown':return proof.get('held') is True and proof.get('comparison_valid') is False
 if kind=='rsi_exit_unknown':return proof.get('held') is True and proof.get('first_event') is True and proof.get('seat') is True and proof.get('age',99)<5 and proof.get('rsi_known') is False
 return False

def partial_audit(events,saved,registered):
 declared=[n for n,*_ in descriptors()];families={n:f for n,f,*_ in descriptors()}
 if len(events)!=48 or len(saved)!=len(set(saved)):raise ValueError('incomplete/duplicate attemptset')
 completed=[];blocked=[]
 for i,name in enumerate(declared):
  start,end=events[2*i:2*i+2]
  if start.get('name')!=name or start.get('status')!='started' or end.get('name')!=name:raise ValueError('attempt order')
  if end.get('status')=='completed':
   if end.get('writes_before')!=1:raise ValueError('completed without one prior save')
   completed.append(name)
  elif end.get('status')=='blocked_unit':
   proof=end.get('proof',{});kind=proof.get('kind')
   if name in saved or not end.get('reason'):raise ValueError('fake blocked save/reason')
   if kind=='cash_unknown':
    exposure=proof.get('actual_cash_exposure');ok=type(exposure) in (float,int) and np.isfinite(exposure) and exposure!=0 and proof.get('pair_valid') is False
   else:ok=neededness(kind,proof) and ((kind=='ma_exit_unknown' and families[name]=='G48B') or (kind=='rsi_exit_unknown' and families[name]=='G48C'))
   if not ok:raise ValueError('unproved or unrelated neededness')
   blocked.append(name)
  else:raise ValueError('foreign exception or unfinished point')
 if saved!=completed or registered!=completed:raise ValueError('native/row/completion mismatch')
 full=family_complete(completed)
 return dict(attempts=24,rows=len(completed),blocked=blocked,complete=full,K={f:'known' if value else None for f,value in full.items()})
