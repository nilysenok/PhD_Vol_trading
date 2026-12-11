"""Pointwise raw-prefix C108 features; inherited standard-day ETL disclosed."""
import math
import numpy as np
import pandas as pd
from c103_inputs import normalize,standard_days


def prepare(frames):
    context=dict(frames=frames,history={},arrays={},groups={},snapshots={})
    dates=set()
    for ticker,raw in frames.items():
        context['history'][ticker]=standard_days(normalize(raw))
        times=pd.DatetimeIndex(raw['vremya']);end=times+pd.Timedelta(minutes=10)
        arrays={k:raw[k].to_numpy() for k in raw.columns};arrays.update(times=times,end=end)
        groups={day:np.flatnonzero(times.normalize()==day) for day in times.normalize().unique()}
        for day,ix in groups.items():
            v=np.maximum(arrays['volume'][ix].astype(float),0.)
            typical=((arrays['high'][ix]+arrays['low'][ix])+arrays['close'][ix])/3
            groups[day]=dict(ix=ix,positive=ix[v>0],volume=np.cumsum(v),turnover=np.cumsum(typical*v))
        context['arrays'][ticker]=arrays;context['groups'][ticker]=groups;dates.update(groups)
    context['calendar']=pd.DatetimeIndex(sorted(dates))
    return context


def levels(context,ticker,day):
    h=context['history'][ticker];i=int(h.index.searchsorted(day,side='left'))-1
    if i<0:
        return {}
    r=h.iloc[i]
    return dict(P=float(r['P']),A=float(r['atr20']),Q0=float(r['vol20']))


def primitive(context,ticker,time):
    day=time.normalize();raw=context['arrays'][ticker];g=context['groups'][ticker].get(day)
    lv=levels(context,ticker,day)
    if g is None or not lv or not all(math.isfinite(v) and v>0 for v in lv.values()):
        return None
    end=raw['end'];positive=g['positive'];n=int(end[positive].searchsorted(time,side='right'))
    if n<6:
        return None
    quote=int(positive[n-1]);lagtime=time-pd.Timedelta(hours=1)
    k=int(end[positive].searchsorted(lagtime,side='right'))-1
    if k<0 or time-end[quote]>pd.Timedelta(minutes=20) or lagtime-end[positive[k]]>pd.Timedelta(minutes=20):
        return None
    count=int(end[g['ix']].searchsorted(time,side='right'));volume=float(g['volume'][count-1])
    c=float(raw['close'][quote]);c60=float(raw['close'][positive[k]])
    w=float(g['turnover'][count-1])/volume;q=volume/lv['Q0'];r=(c-c60)/lv['A']
    if not all(math.isfinite(v) for v in (c,c60,w,q,r)):
        raise ValueError('nonfinite defined primitive')
    signal=int(raw['times'].searchsorted(time-pd.Timedelta(minutes=10)))
    own=signal<len(raw['times']) and end[signal]==time and float(raw['volume'][signal])>0
    return dict(C=c,W=w,q=q,r=r,levels=lv,signal_bar=signal,own=own)


def median(values):
    values=sorted(values);n=len(values)
    return values[n//2] if n%2 else (values[n//2-1]+values[n//2])/2


def at_time(context,time):
    time=pd.Timestamp(time)
    if time in context['snapshots']:
        return context['snapshots'][time]
    pr={t:primitive(context,t,time) for t in sorted(context['frames'])};result={}
    for ticker,p in pr.items():
        peers=[t for t,v in pr.items() if t!=ticker and v is not None]
        ready=p is not None and p['own'] and len(peers)>=8
        row=dict(ticker=ticker,signal_time=time,day=time.normalize(),ready=ready,
                 peer_ids=peers,features=None,signal_bar=None if p is None else p['signal_bar'])
        if p is not None:
            row.update(C=p['C'],W=p['W'],levels=p['levels'])
        if ready:
            a=p['levels']['A'];pivot=p['levels']['P'];v=[pr[t] for t in peers]
            b=sum(int(j['C']>j['levels']['P'])-int(j['C']<j['levels']['P']) for j in v)/len(v)
            row['features']=[(p['C']-pivot)/a,(p['C']-p['W'])/a,p['r'],p['q'],b,
                             p['q']-median([j['q'] for j in v]),p['r']-median([j['r'] for j in v]),(pivot-p['W'])/a]
        result[ticker]=row
    context['snapshots'][time]=result
    return result


def fresh_rows(context):
    return [row for day in context['calendar'] if day.weekday()<5
            for row in at_time(context,day+pd.Timedelta(hours=12)).values()]


def extend(row,head,paper=None):
    if not row['ready']:
        return None
    x=list(row['features'])
    if head=='M1':
        a=row['levels']['A']/row['C'];x.extend([a,.001/a])
    elif head=='CONT':
        now=row['signal_time'];a=paper['Aentry']
        x.extend([(row['C']-paper['lower'])/a,(paper['target']-row['C'])/a,
                  (paper['deadline']-now).total_seconds()/86400,
                  (now-paper['entry_time']).total_seconds()/86400])
    return x
