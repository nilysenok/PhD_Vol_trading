"""Pure independent C119 counters, exact peer comparisons, and excursion records."""
from fractions import Fraction
import pandas as pd


def slots(raw,day):
    times=pd.DatetimeIndex(raw.vremya);lo=times.searchsorted(day);hi=times.searchsorted(day+pd.Timedelta(days=1))
    return {r.vremya:r for r in raw.iloc[lo:hi].itertuples()}


def recovery(raw,day,minimum):
    at=slots(raw,day);restored=[];failed=[];first=-1
    for s in pd.date_range(day+pd.Timedelta(hours=11),day+pd.Timedelta(minutes=1060),freq='10min'):
        row=at.get(s);prior=at.get(s-pd.Timedelta(minutes=10))
        if row is None or prior is None or row.volume<=0 or prior.volume<=0:continue
        if row.open<prior.close and row.close>row.open and row.close>=prior.close:restored.append(int(row.bar))
        if row.open>prior.close and row.close<row.open and row.close<=prior.close:failed.append(int(row.bar))
        if first<0 and len(restored)>=minimum and len(restored)>len(failed):first=int(row.bar)
    return dict(R=restored,G=failed,first=first),bool(first>=0 and len(restored)>len(failed))


def price_ratios(contexts,day):
    values={}
    for t,ctx in sorted(contexts.items()):
        raw=ctx['bars'];rows=[];times=pd.DatetimeIndex(raw.vremya)
        for minute in (650,770,1060):
            at=day+pd.Timedelta(minutes=minute);i=int(times.searchsorted(at))
            if i>=len(raw) or times[i]!=at or raw.volume.iloc[i]<=0:break
            rows.append(Fraction.from_float(float(raw.close.iloc[i])))
        if len(rows)==3:values[t]=(rows[1]/rows[0],rows[2]/rows[0])
    return values


def ranks(contexts,ticker,day,mid,offset,cache=None):
    cache={} if cache is None else cache
    if day not in cache:cache[day]=price_ratios(contexts,day)
    values=cache[day]
    own=values[ticker];peers=sorted(t for t in values if t!=ticker)
    a=sum(values[t][0]<own[0] for t in peers);b=sum(values[t][1]<own[1] for t in peers);n=len(peers)
    stats=dict(J=peers,a=int(a),b=int(b),mid=int(mid));num=(3,4,5)[offset+1]
    return stats,bool(n>=8 and 4*a<=n and 8*b>num*n),n


def excursions(raw,day,level,offset):
    at=slots(raw,day);previous=at[day+pd.Timedelta(minutes=650)].close
    active=None;pairs=[];broken=False
    for s in pd.date_range(day+pd.Timedelta(hours=11),day+pd.Timedelta(minutes=1060),freq='10min'):
        row=at.get(s)
        if row is None or row.volume<=0:broken=True;break
        if active is None and previous>=level and row.close<level:
            active=dict(start=int(row.bar),time=s,low=float(row.close),volume=Fraction())
        if active is not None:
            active['low']=min(active['low'],float(row.close));active['volume']+=Fraction.from_float(float(row.volume))
            if row.close>=level:
                tau=int((s-active['time'])/pd.Timedelta(minutes=10))
                pairs.append([active['start'],int(row.bar),active['low'].hex(),str(active['volume']),tau]);active=None
                if len(pairs)==2:break
        previous=float(row.close)
    hit=False
    if len(pairs)==2:
        one,two=pairs;factor=Fraction((3,4,5)[offset+1],4)
        hit=float.fromhex(two[2])>float.fromhex(one[2]) and Fraction(two[3])<factor*Fraction(one[3]) and two[4]<=one[4]
    return dict(L=float(level).hex(),pairs=pairs),bool(hit),broken
