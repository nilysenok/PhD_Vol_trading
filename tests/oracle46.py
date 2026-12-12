"""Independent SCIENCE46 mathematics; written before producer source/API review."""
import math
import numpy as np
C02='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
S3H='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
SPECS={'G46A':((20,60),(0,15)),'G46B':((20,60),(35,50)),'G46C':((20,40),(25,50))}
BOUNDARY=np.datetime64('2015-01-20','D')
def point_name(f,x,y,suffix='+dv'):
 token={'G46A':'acfe','G46B':'dse','G46C':'dise'}[f]+str(x)+'q'+str(y)
 return C02[:-3].replace('+mf100e50','+'+token+'+mf100e50')+suffix
def descriptors():return [(point_name(f,x,y,s),f,x,y,s) for s in ('+dv','') for f,(xx,yy) in SPECS.items() for x in xx for y in yy]
def prices(x):
 a=np.asarray(x,float)
 if a.ndim!=1 or not np.isfinite(a).all() or (a<=0).any():raise ValueError('bad own prices')
 return a

def correlation_returns(r):
 r=list(map(float,r))
 if len(r)<2 or not all(math.isfinite(x) for x in r):raise ValueError('bad returns')
 x,y=r[:-1],r[1:];mx=math.fsum(x)/len(x);my=math.fsum(y)/len(y)
 xx=[v-mx for v in x];yy=[v-my for v in y]
 a=math.fsum(v*v for v in xx);b=math.fsum(v*v for v in yy)
 if a==0 or b==0:return float('nan')
 den=math.sqrt(a*b);num=math.fsum(u*v for u,v in zip(xx,yy))
 if not math.isfinite(den) or not math.isfinite(num) or den==0:raise ValueError('correlation arithmetic')
 return num/den

def downside_returns(r):
 r=list(map(float,r))
 if not r or not all(math.isfinite(x) for x in r):raise ValueError('bad returns')
 if all(x==0 for x in r):return .5
 den=math.fsum(x*x for x in r);num=math.fsum(min(x,0)**2 for x in r)
 if den==0 or not math.isfinite(den) or not math.isfinite(num):raise ValueError('quadratic arithmetic')
 return num/den

def pair_mask(mask,n):
 m=np.ones(n,bool) if mask is None else np.asarray(mask,bool)
 if m.shape!=(n,):raise ValueError('pair shape')
 return m

def return_feature(close,w,valid,scalar):
 c=prices(close)
 if type(w) is not int or w<(2 if scalar is correlation_returns else 1):raise ValueError('window')
 mask=pair_mask(valid,len(c)-1);out=np.full(len(c),np.nan)
 for k in range(w,len(c)):
  if not mask[k-w:k].all():continue
  r=[math.log(float(c[j]/c[j-1])) for j in range(k-w+1,k+1)]
  if not all(math.isfinite(v) for v in r):raise ValueError('log arithmetic')
  out[k]=scalar(r)
 return out

def lag1(close,w,valid=None):return return_feature(close,w,valid,correlation_returns)
def downside(close,w,valid=None):return return_feature(close,w,valid,downside_returns)
def disagreement(opening,close,w,gap_valid=None,intra_valid=None):
 o,c=prices(opening),prices(close)
 if o.shape!=c.shape or type(w) is not int or w<1:raise ValueError('shape/window')
 gap=pair_mask(gap_valid,len(c)-1);body=pair_mask(intra_valid,len(c)-1);out=np.full(len(c),np.nan)
 for k in range(w,len(c)):
  if not (gap[k-w:k]&body[k-w:k]).all():continue
  flags=[]
  for j in range(k-w+1,k+1):
   g=math.log(float(o[j]/c[j-1]));h=math.log(float(c[j]/o[j]))
   if not math.isfinite(g) or not math.isfinite(h):raise ValueError('log arithmetic')
   flags.append((o[j]>c[j-1] and c[j]<o[j]) or (o[j]<c[j-1] and c[j]>o[j]))
  out[k]=sum(flags)/w
 return out

def phase(base,bar_days,own_days,value,threshold,ge=False,allow=None):
 b=np.asarray(base,bool);days=np.asarray(bar_days,dtype='datetime64[D]');own=np.asarray(own_days,dtype='datetime64[D]')
 q=np.zeros(len(b),bool);allow=np.ones(len(b),bool) if allow is None else np.asarray(allow,bool);admit=False
 for i,on in enumerate(b):
  if not on:admit=False;continue
  if i==0 or not b[i-1]:
   candidates=[j for j,d in enumerate(own) if d<days[i]];k=candidates[-1] if candidates else -1
   admit=k>=0 and np.isfinite(value[k]) and (value[k]>=threshold if ge else value[k]<=threshold)
  q[i]=bool(admit and allow[i])
 return q

def unit_pairs(ticker,days,decision=None):
 d=np.asarray(days,dtype='datetime64[D]')
 if decision is not None and (d>=np.datetime64(decision,'D')).any():raise ValueError('unavailable unit endpoint')
 return np.ones(len(d)-1,bool) if ticker!='IRAO' else ((d[:-1]<BOUNDARY)==(d[1:]<BOUNDARY))
def phase_allow(ticker,base,days):
 era=np.asarray(days,dtype='datetime64[D]')>=BOUNDARY;allow=np.ones(len(base),bool);start=None
 for i,on in enumerate(base):
  if not on:start=None;continue
  if start is None:start=bool(era[i])
  allow[i]=(bool(era[i])==start) if ticker=='IRAO' else True
 return allow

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


def allocation(signal,gate,order,n,mult):
    signal=np.asarray(signal,bool);out=np.zeros(signal.shape)
    for i in range(len(signal)):
        held=[j for j in order[i][:n] if j>=0 and signal[i,j] and gate[i,j]]
        for j in held:out[i,j]=17*min(1/len(held),.5)*mult[i,j]
    return out


def money(close,opening,state,div=None,cm=None,xc=None):
    c=prices(close);o=prices(opening);s=np.asarray(state,float)
    s=s if cm is None else s*np.asarray(cm,float)
    p=np.zeros(len(s));pp=p.copy();g=p.copy();gn=p.copy();cost=p.copy();entry=p.copy()
    for i in range(1,len(s)):
        p[i]=s[i-1];pp[i]=s[i-2] if i>=2 else 0.
        if xc is not None:pp[i]*=1-xc[i-1]
        g[i]=p[i]*math.log(c[i]/c[i-1])
        gn[i]=pp[i]*math.log(o[i]/c[i-1])+p[i]*math.log(c[i]/o[i])
        if div is not None:
            g[i]+=p[i]*math.log1p(div[i]/c[i]);gn[i]+=pp[i]*math.log1p(div[i]/o[i])
        cost[i]=.0005*abs(p[i]-p[i-1]);entry[i]=p[i] if p[i]>0 and p[i-1]==0 else 0.
    return dict(pos=p,g_close=g,g_next=gn,cost=cost,entries=entry,p=p,pp=pp)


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

