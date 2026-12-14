"""Independent prior-only descriptive labels and signed individual drawdowns."""
import bisect,math
import pandas as pd
from revision_market_check_core import START,END,day
R=['t','d','regime','vol','liq']
J='i t peak bottom recovery dd sync other'.split()


def median(values):
    z=sorted(values);n=len(z);return z[n//2] if n%2 else (z[n//2-1]+z[n//2])/2.


def sign(value):return int(value>0)-int(value<0)


def labels(frames,calendar):
    closes={};turnover={};features={};regimes={}
    for t,b in frames.items():
        closes[t]={};turnover[t]={}
        for d,f in b.groupby(b.vremya.dt.normalize(),sort=True):
            closes[t][d]=float(f.close.iloc[-1])
            turnover[t][d]=None if not {'high','low','volume'}<=set(f) else math.fsum((((float(r.high)+float(r.low))+float(r.close))/3.)*float(r.volume) for r in f.itertuples())
    for k,d in enumerate(calendar):
        values=[]
        if k>=21:
            for t in frames:
                a=closes[t].get(calendar[k-1]);b=closes[t].get(calendar[k-21])
                if a is not None and b is not None:values.append(a/b-1.)
        regimes[d]=sign(median(values)) if len(values)>=9 else None
    rows=[]
    for t in sorted(frames):
        historical_vol=[];historical_liq=[]
        for k,d in enumerate(calendar):
            rms=liquidity=None
            if k>=21:
                prices=[closes[t].get(x) for x in calendar[k-21:k]]
                if all(x is not None for x in prices):
                    logs=[math.log(prices[j]/prices[j-1]) for j in range(1,21)];rms=math.sqrt(math.fsum(x*x for x in logs)/20.)
            if k>=20:
                values=[turnover[t].get(x) for x in calendar[k-20:k]]
                if all(x is not None for x in values):liquidity=median(values)
            v=sign(rms-median(historical_vol)) if rms is not None and len(historical_vol)>=20 else None
            q=sign(liquidity-median(historical_liq)) if liquidity is not None and len(historical_liq)>=20 else None
            if START<=d<END:rows.append(dict(t=t,d=day(d),regime=regimes[d],vol=v,liq=q))
            if rms is not None:bisect.insort(historical_vol,rms)
            if liquidity is not None:bisect.insort(historical_liq,liquidity)
    f=pd.DataFrame(rows,columns=R)
    for key in ('regime','vol','liq'):f[key]=pd.array(f[key],dtype='Int64')
    return f


def drawdowns(daily):
    rows=[]
    for i,book in daily.groupby('i',sort=True):
        losses=book.groupby('d').net.apply(lambda x:sum(float(v)<0 for v in x))
        for t,f in book.groupby('t',sort=True):
            f=f.sort_values('d');dates=list(f.d);values=[float(x) for x in f.net];path=[];total=0.
            for value in values:total=total+value;path.append(total)
            peak=None;deviation=[]
            for value in path:peak=value if peak is None else max(peak,value);deviation.append(value-peak)
            dd=min(deviation,default=0.)
            if dd==0:rows.append(dict(i=int(i),t=t,peak=None,bottom=None,recovery=None,dd=0.,sync=0.,other=0.));continue
            bottom=deviation.index(dd);top=max(path[:bottom+1]);start=path.index(top);recovery=next((k for k in range(bottom+1,len(path)) if path[k]>=top),None)
            sync=math.fsum(values[k] for k in range(start+1,bottom+1) if losses[dates[k]]>=3);other=math.fsum(values[k] for k in range(start+1,bottom+1) if losses[dates[k]]<3)
            rows.append(dict(i=int(i),t=t,peak=dates[start],bottom=dates[bottom],recovery=None if recovery is None else dates[recovery],dd=dd,sync=sync,other=other))
    return pd.DataFrame(rows,columns=J)
