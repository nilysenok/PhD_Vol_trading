"""Independent exact two-leg peer ballots, with causal deferred raw-domain errors."""
import math
import numpy as np
import pandas as pd
from c110_independent_source import prepare

TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
EVENT=['ticker','source_id','strategy','bar','signal_start','signal_time','signal_date','admission_ready','Q0','L_star','reason']
TRIPLES=['ticker','bar','i0','i1','a','b','complete','peers','n','sa','sb','ready','level','hit','first']


def require(ok,message):
    if not ok:raise ValueError(message)


def domain(row):
    try:o,h,low,c,v=(float(row[k]) for k in ('open','high','low','close','volume'))
    except (ValueError,TypeError):return False
    return bool(np.isfinite([o,h,low,c,v]).all() and min(o,h,low,c)>0 and v>=0
        and h>=max(o,c) and low<=min(o,c) and h>=low)


def normalize(basket):
    require(set(basket)==set(TICKERS),'Fixed17 source basket required')
    raw={};errors=[]
    for ticker,frame in sorted(basket.items()):
        value=frame.copy(deep=True).reset_index(drop=True)
        times=pd.DatetimeIndex(pd.to_datetime(value.vremya))
        require(times.tz is None and not times.hasnans and times.is_unique and times.is_monotonic_increasing,'Raw time schema')
        require(len(times)<2 or (np.diff(times.asi8)>=600000000000).all(),'Overlapping own raw')
        value['vremya']=times
        for i,row in value.iterrows():
            try:badopen=not(math.isfinite(float(row.open)) and float(row.open)>0)
            except (TypeError,ValueError):badopen=True
            if badopen:errors.append((times[i],1,ticker,i,'open'))
            elif not domain(row):errors.append((times[i]+pd.Timedelta(minutes=10),0,ticker,i,'close'))
        raw[ticker]=value
    return raw,min(errors) if errors else None


def empty_context(frame,ticker):
    value=frame.copy();value['bar']=np.array([],dtype=np.int64)
    value['den']=pd.Series(dtype='datetime64[ns]');value['decision_time']=pd.Series(dtype='datetime64[ns]')
    std=value.copy()
    for key in ('P','R3','Cprev_day','A14','Vbar20','A20','Q0','native_history','Wstd','std_volume'):
        std[key]=pd.Series(dtype=float)
    days=pd.DataFrame(columns=['A20','Q0','native_history']);days.index=pd.DatetimeIndex([],name='den')
    return dict(bars=value,standard=std,days=days,ticker=ticker)


def contexts(raw,error):
    output={}
    for ticker,frame in raw.items():
        times=pd.DatetimeIndex(frame.vremya)
        if error is not None:
            cutoff,phase,*_=error
            mask=times+pd.Timedelta(minutes=10)<=cutoff if phase else times+pd.Timedelta(minutes=10)<cutoff
            frame=frame.loc[mask].copy()
        output[ticker]=prepare(frame,ticker) if len(frame) else empty_context(frame,ticker)
    return output


def ready_levels(ctx,strategy):
    std=ctx['standard'];n=len(ctx['bars'])
    ready=np.zeros(n,dtype=bool);threshold=np.zeros(n);level=np.zeros(n,dtype=bool)
    if len(std)==0:return ready,threshold,level
    for key,k in (('R3',1),('A14',15),('Vbar20',20),('A20',21),('Q0',20)):
        value=std[key].to_numpy(float)
        require(not (np.isinf(value)|(value<0)|((std.native_history.to_numpy()>=k)&~np.isfinite(value))).any(),'Defined indicator ERROR '+key)
    require(not ((std.std_volume.to_numpy()>0)&~np.isfinite(std.Wstd.to_numpy(float))).any(),'Defined VWAP ERROR')
    ok=np.isfinite(std[['R3','Wstd','A14','Vbar20','A20','Q0']].to_numpy(float)).all(axis=1)
    ok&=(std[['A14','Vbar20','A20','Q0']].to_numpy(float)>0).all(axis=1)
    bars=std.bar.to_numpy(int);values=std.R3.to_numpy(float) if strategy=='S5' else std.Wstd.to_numpy(float)+.6*std.A14.to_numpy(float)
    ready[bars]=ok;threshold[bars]=np.where(ok,values,0.)
    level[bars]=ok&(std.close.to_numpy(float)>values if strategy=='S5' else std.close.to_numpy(float)>=values)
    return ready,threshold,level


def ballots(contexts,h):
    require(type(h) is int and h in (20,30,40),'Invalid h')
    starts=pd.DatetimeIndex(sorted({s for ctx in contexts.values() for s in ctx['bars'].vremya if
        s.weekday()<5 and s.value%600000000000==0 and 660<=s.hour*60+s.minute<1070}))
    count=len(starts);arrays={key:np.zeros((count,17),dtype=np.int64) for key in ('bar','i0','i1','a','b','complete')}
    for j,ticker in enumerate(TICKERS):
        raw=contexts[ticker]['bars'];times=pd.DatetimeIndex(raw.vremya)
        idx=[times.get_indexer(starts-pd.Timedelta(minutes=d)) for d in (2*h,h,0)]
        for k,d in enumerate((2*h,h,0)):
            at=starts-pd.Timedelta(minutes=d)
            valid=(at.normalize()==starts.normalize())&(at.hour*60+at.minute>=600)&(at.hour*60+at.minute<1140)
            idx[k][~valid]=-1
        i0,i1,i2=idx;arrays['bar'][:,j]=i2;arrays['i0'][:,j]=i0;arrays['i1'][:,j]=i1
        if len(raw)==0:continue
        volume=raw.volume.to_numpy(float);close=raw.close.to_numpy(float)
        ok=(i0>=0)&(i1>=0)&(i2>=0)
        ok&=(volume[np.maximum(i0,0)]>0)&(volume[np.maximum(i1,0)]>0)&(volume[np.maximum(i2,0)]>0)
        arrays['complete'][:,j]=ok
        arrays['a'][ok,j]=np.sign(close[i1[ok]]-close[i0[ok]]).astype(int)
        arrays['b'][ok,j]=np.sign(close[i2[ok]]-close[i1[ok]]).astype(int)
    arrays['mask']=(arrays['complete']*(1<<np.arange(17))).sum(axis=1)
    arrays['n']=arrays['complete'].sum(axis=1);arrays['sa']=arrays['a'].sum(axis=1);arrays['sb']=arrays['b'].sum(axis=1)
    return starts,arrays


def generate(contexts,name,h=30,prepared=None):
    require(name in tuple(f'C114:S{s}-{m}' for s in (5,6) for m in (1,2,3)),'Unknown policy')
    strategy=name[5:7];mechanism=int(name[-1]);records=[];events=[]
    starts,matrix=ballots(contexts,h) if prepared is None else prepared
    for j,ticker in enumerate(TICKERS):
        ctx=contexts[ticker];ready,threshold,level=ready_levels(ctx,strategy)
        valid=(matrix['bar'][:,j]>=0)&(starts.hour*60+starts.minute<(1070 if strategy=='S5' else 1020))
        indexes=np.flatnonzero(valid);bars=matrix['bar'][indexes,j];days=set()
        for k,bar in zip(indexes,bars):
            a,b=int(matrix['a'][k,j]),int(matrix['b'][k,j]);complete=bool(matrix['complete'][k,j])
            sa,sb=int(matrix['sa'][k]-a),int(matrix['sb'][k]-b);n=int(matrix['n'][k]-complete)
            pattern=(a==1 and b==1 and sa<=0 and sb>0) if mechanism==1 else (a<=0 and b==1 and sa>0 and sb>0) if mechanism==2 else (a==1 and b==1 and sa>0 and sb<0)
            hit=bool(complete and n>=8 and ready[bar] and level[bar] and pattern)
            start=starts[k];day=start.normalize();first=bool(hit and day not in days)
            records.append(dict(ticker=ticker,bar=int(bar),i0=int(matrix['i0'][k,j]),i1=int(matrix['i1'][k,j]),
                a=a,b=b,complete=complete,peers=int(matrix['mask'][k])&~(1<<j),n=n,sa=sa,sb=sb,
                ready=bool(ready[bar]),level=bool(level[bar]),hit=hit,first=first))
            if first:
                days.add(day);at=start+pd.Timedelta(minutes=10)
                events.append(dict(ticker=ticker,source_id=f'C114|{strategy}|{ticker}|{at.isoformat()}|{name}|{h}',
                    strategy=strategy,bar=int(bar),signal_start=start,signal_time=at,signal_date=day,
                    admission_ready=True,Q0=float(ctx['days'].loc[day,'Q0']),L_star=float(threshold[bar]),reason='ready'))
    return dict(events=pd.DataFrame(events,columns=EVENT),triples=pd.DataFrame(records,columns=TRIPLES))
