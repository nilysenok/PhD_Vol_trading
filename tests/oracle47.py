"""Independent SCIENCE47 state machines; no producer/source imports or I/O."""
import math
import numpy as np
C02='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
S3H='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
SPECS={'G47A':((6,11),(1,2)),'G47B':((10,20),(2,3)),'G47C':((2,3),(1,3))}
SCALE=17/3
class UnknownHold(ValueError):pass

def point_name(f,x,y,suffix='+dv'):
 token={'G47A':f'stcal{x}e{y}','G47B':f'v3dn{x}q{y}','G47C':f'pb{x}t{y}b50'}[f]
 return C02[:-3].replace('+mf100e50','+'+token+'+mf100e50')+suffix
def descriptors():return [(point_name(f,x,y,s),f,x,y,s) for s in ('+dv','') for f,(xx,yy) in SPECS.items() for x in xx for y in yy]
def prices(x):
 a=np.asarray(x,float)
 if a.ndim!=1 or not np.isfinite(a).all() or (a<=0).any():raise ValueError('bad prices')
 return a

def dates_unique(days):
 d=np.asarray(days,dtype='datetime64[D]')
 if d.ndim!=1 or np.isnat(d).any() or (np.diff(d)<=np.timedelta64(0,'D')).any():raise ValueError('bad observed dates')
 return d

def calendar_events(days,k,e):
 d=dates_unique(days)
 if type(k) is not int or k<1 or type(e) is not int or e<1:raise ValueError('calendar parameters')
 first=np.zeros(len(d),bool);other=first.copy();previous=None;ordinal=0
 for i,day in enumerate(d):
  month=day.astype('datetime64[M]');ordinal=ordinal+1 if month==previous else 1
  first[i]=ordinal==1;other[i]=ordinal==k and int(month.astype(int))%e==0
  previous=month
 return first,other

def book(signal,mult,orders,flags,events):
 sig=np.asarray(signal,bool);m=np.asarray(mult,float);g=np.asarray(flags,bool);event=np.asarray(events,bool)
 if sig.ndim!=2 or m.shape!=sig.shape or g.shape!=sig.shape or event.shape!=(len(sig),) or len(orders)!=len(sig):raise ValueError('book shapes')
 if not np.isfinite(m).all() or ((m!=.5)&(m!=1)).any():raise ValueError('book multiplier')
 out=np.zeros(sig.shape);chosen=[];permitted=np.zeros(sig.shape[1],bool)
 for i in range(len(sig)):
  if event[i]:
   chosen=list(orders[i])
   if len(chosen)>3 or len(set(chosen))!=len(chosen):raise ValueError('book roster')
   permitted=g[i].copy()
  active=[j for j in chosen if sig[i,j] and permitted[j]]
  for j in active:out[i,j]=min(1/len(active),.5)*m[i,j]
 return out

def combine(a,b=None):
 a=np.asarray(a,float);u=a.copy() if b is None else .5*a+.5*np.asarray(b,float)
 if not np.isfinite(u).all() or (u<0).any() or (u>.5+1e-12).any() or (u.sum(axis=1)>1+1e-12).any():raise ValueError('desired capital cap')
 return 17*u

def daily_channel(high,low,close,n,valid=None):
 h,l,c=prices(high),prices(low),prices(close)
 if h.shape!=l.shape or h.shape!=c.shape or (l>c).any() or (h<c).any():raise ValueError('daily OHLC')
 valid=np.ones(len(c),bool) if valid is None else np.asarray(valid,bool)
 if valid.shape!=c.shape:raise ValueError('daily validity shape')
 state=False;out=[];reasons=[]
 for k in range(len(c)):
  if k<n:out.append(False);reasons.append('history');continue
  if not valid[k]:state=None;reasons.append('unit')
  else:
   upper=max(h[k-n:k]);lower=min(l[k-n:k])
   if c[k]>upper:state=True
   elif c[k]<lower:state=False
   reasons.append('unknown' if state is None else 'known')
  out.append(state)
 return out,reasons

def completed_state(daily_days,states,bar_days):
 d=dates_unique(daily_days);b=np.asarray(bar_days,dtype='datetime64[D]');out=[]
 for day in b:
  past=[i for i,x in enumerate(d) if x<day];out.append(states[past[-1]] if past else False)
 return out

def voter(votes,q,market_good):
 v=np.asarray(votes,dtype=object);market=np.asarray(market_good,bool)
 if v.ndim!=2 or v.shape[1]!=3 or len(market)!=len(v):raise ValueError('voter shape')
 live=False;weight=1.;out=[];mult=[];reasons=[]
 for i,row in enumerate(v):
  if any(x is not None and not isinstance(x,(bool,np.bool_)) for x in row):raise ValueError('invalid vote flag')
  yes=sum(x is not None and bool(x) for x in row);unknown=sum(x is None for x in row)
  if live:
   if yes:reason='hold'
   elif unknown:raise UnknownHold('necessary unknown hold exit')
   else:live=False;reason='exit'
  elif yes>=q:live=True;weight=1. if market[i] else .5;reason='entry'
  else:reason='entry_unknown' if yes+unknown>=q else 'cash'
  out.append(live);mult.append(weight);reasons.append(reason)
 return np.asarray(out,bool),np.asarray(mult),reasons

def setup(close,n,valid=None):
 c=prices(close);ok=np.ones(len(c)-1,bool) if valid is None else np.asarray(valid,bool)
 if ok.shape!=(len(c)-1,):raise ValueError('setup pair shape')
 out=[]
 for k in range(len(c)):
  if k<n+1:out.append(False);continue
  if not ok[k-n-1:k].all():out.append(None);continue
  down=all(c[j]<c[j-1] for j in range(k-n,k));out.append(bool(down and c[k]>c[k-1]))
 return out

def pullback(keys,days,event_keys,setups,previous_st,current_st,eligible,market_good,t,allow=None):
 keys=np.asarray(keys,int);days=np.asarray(days,dtype='datetime64[D]');session=np.zeros(len(keys),int)
 for i in range(1,len(keys)):session[i]=session[i-1]+int(days[i]!=days[i-1])
 live=False;start=None;last_exit=None;seen=set();weight=1.;raw=[];effective=[];multipliers=[];why=[]
 allow=np.ones(len(keys),bool) if allow is None else np.asarray(allow,bool)
 for i,key in enumerate(keys):
  j=event_keys[i];fresh=j is not None and j not in seen
  if fresh:seen.add(j)
  exited=False;reason='cash'
  if live:
   if not current_st[i] or not eligible[i] or session[i]-start>=t:
    live=False;last_exit=key;exited=True;reason='exit'
   else:reason='hold'
  if not live and not exited and fresh:
   if setups[i] is True and previous_st[i] and current_st[i] and eligible[i] and (last_exit is None or j>last_exit):
    live=True;start=session[i];weight=1. if market_good[i] else .5;reason='entry'
   else:reason='discard'
  raw.append(live);effective.append(live and allow[i]);multipliers.append(weight);why.append(reason)
 return dict(raw=np.asarray(raw,bool),effective=np.asarray(effective,bool),mult=np.asarray(multipliers),reason=why)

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

def percentile(high,momentum,level_valid=None):
    a=np.asarray(high,float);b=np.asarray(momentum,float)
    valid=np.isfinite(a)&np.isfinite(b)
    if level_valid is not None:valid&=np.asarray(level_valid,bool)
    ids=list(np.flatnonzero(valid));out=np.full(len(a),-np.inf)
    for j in ids:
        if len(ids)==1:out[j]=.5;continue
        values=[]
        for x in (a,b):
            lower=sum(x[i]<x[j] for i in ids);equal=sum(x[i]==x[j] for i in ids)
            values.append((lower+(equal-1)/2)/(len(ids)-1))
        out[j]=sum(values)/2
    return out


def shortfall(sharpe,ret,dd,wr):
    return max(0.,(.92-sharpe)/.92,(14.8-ret)/14.8,(abs(dd)-28)/28,(52.2-wr)/52.2)


def order_candidates(rows):
    left=list(rows);out=[]
    while left:
        low=min(r['K'] for r in left)
        tied=[r for r in left if r['K']==low or r['K']-low<.005]
        best=min(tied,key=lambda r:(-r['sharpe'],r['complexity'],r['num']))
        out.append(best['name']);left.remove(best)
    return out

