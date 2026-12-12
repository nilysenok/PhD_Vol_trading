"""Independent card45 scalar mathematics; no production imports or file I/O."""
import math
import numpy as np

C02='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
S3H='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
SPECS={'G45A':((42,84),(50,75)),'G45B':((50,60),(2,4)),'G45C':((10,20),(50,75))}
BOUNDARY=np.datetime64('2015-01-20','D')


def point_name(family,x,y,suffix='+dv'):
    token=(f'ltce{x}q{y}' if family=='G45A' else 'ltce63q75' if family=='G45B'
           else f'ltce63q75+ove{x}q{y}')
    stem=C02[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    if family=='G45B':stem=stem.replace('wpa504p50top3',f'wpa504p{x}top{y}')
    return stem+suffix


def descriptors():
    return [(point_name(f,x,y,s),f,x,y,s) for s in ('+dv','')
            for f,(xx,yy) in SPECS.items() for x in xx for y in yy]


def valid_prices(values):
    a=np.asarray(values,float)
    if a.ndim!=1 or not np.isfinite(a).all() or (a<=0).any():raise ValueError('invalid own prices')
    return a


def tail(close,w,valid=None):
    c=valid_prices(close);valid=np.ones(len(c)-1,bool) if valid is None else np.asarray(valid,bool)
    if valid.shape!=(len(c)-1,):raise ValueError('pair shape')
    out=np.full(len(c),np.nan)
    for k in range(w,len(c)):
        if not all(valid[k-w:k]):continue
        losses=[max(0.,-math.log(float(c[j]/c[j-1]))) for j in range(k-w+1,k+1)]
        total=math.fsum(losses);out[k]=math.fsum(sorted(losses,reverse=True)[:3])/total if total else 0.
    return out


def overlap(high,low,w,valid=None):
    h=valid_prices(high);l=valid_prices(low)
    if h.shape!=l.shape or (h<l).any():raise ValueError('range shape/order')
    valid=np.ones(len(h)-1,bool) if valid is None else np.asarray(valid,bool)
    if valid.shape!=(len(h)-1,):raise ValueError('pair shape')
    out=np.full(len(h),np.nan)
    for k in range(w,len(h)):
        if not all(valid[k-w:k]):continue
        steps=[]
        for j in range(k-w+1,k+1):
            intersection=max(0.,min(h[j-1],h[j])-max(l[j-1],l[j]))
            enclosing=max(h[j-1],h[j])-min(l[j-1],l[j])
            steps.append(intersection/enclosing if enclosing else 1.)
        out[k]=math.fsum(steps)/w
    return out


def phase(base,bar_days,own_days,tail_value,tail_q,overlap_value=None,overlap_q=None,allow=None):
    b=np.asarray(base,bool);days=np.asarray(bar_days,dtype='datetime64[D]')
    own=np.asarray(own_days,dtype='datetime64[D]');q=np.zeros(len(b),bool)
    allow=np.ones(len(b),bool) if allow is None else np.asarray(allow,bool)
    admit=False
    for i,on in enumerate(b):
        if not on:admit=False;continue
        if i==0 or not b[i-1]:
            k=-1
            for j,date in enumerate(own):
                if date<days[i]:k=j
                else:break
            admit=k>=0 and np.isfinite(tail_value[k]) and tail_value[k]<=tail_q
            if overlap_value is not None:
                admit=admit and np.isfinite(overlap_value[k]) and overlap_value[k]<=overlap_q
        q[i]=bool(on and admit and allow[i])
    return q


def unit_pairs(ticker,days):
    d=np.asarray(days,dtype='datetime64[D]')
    return np.ones(len(d)-1,bool) if ticker!='IRAO' else ((d[:-1]<BOUNDARY)==(d[1:]<BOUNDARY))


def phase_allow(ticker,base,days):
    era=np.asarray(days,dtype='datetime64[D]')>=BOUNDARY
    allow=np.ones(len(base),bool);start=None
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
    c=valid_prices(close);o=valid_prices(opening);s=np.asarray(state,float)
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
