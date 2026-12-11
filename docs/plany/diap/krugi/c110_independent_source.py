"""Own C110 native levels/events; no author source, market reader or fit import."""
from bisect import bisect_left
import math
import numpy as np
import pandas as pd


SIGNED=(-2.,-1.,-.5,0.,.5,1.,2.)
VOLUME=(0.,1.,2.,3.,4.,6.,8.)


def require(ok,message):
    if not ok:raise ValueError(message)


def bins(x):
    require(len(x)==4 and all(math.isfinite(z) for z in x),'invalid defined X4')
    return [sum(edge<value for edge in (VOLUME if j==1 else SIGNED)) for j,value in enumerate(x)]


def daily(raw):
    """Native standard-day HLC includes zero-volume bars, previous days only later."""
    minute=raw.vremya.dt.hour*60+raw.vremya.dt.minute
    mask=(raw.vremya.dt.dayofweek<5)&(minute>=600)&(minute<1140)
    std=raw.loc[mask].copy()
    columns=['open','high','low','close','volume']
    if len(std):
        require(np.isfinite(std[columns].to_numpy(float)).all(),'corrupt defined source OHLCV')
        require((std[['open','high','low','close']].to_numpy(float)>0).all(),'invalid source price')
        require((std.volume>=0).all(),'negative source volume')
    rows=[];volume_sums=std.groupby('den',sort=True).volume.sum()
    for date,part in std.groupby('den',sort=True):
        rows.append(dict(den=date,open=float(part.open.iloc[0]),high=float(part.high.max()),
            low=float(part.low.min()),close=float(part.close.iloc[-1]),
            volume=float(volume_sums.loc[date]),nbar=len(part)))
    days=pd.DataFrame(rows,columns=['den']+columns+['nbar']).set_index('den')
    return std,days


def prior_days(days,dates):
    history=list(days.index);records=[];true_ranges=[]
    for j,row in enumerate(days.itertuples()):
        if j==0:true_ranges.append(float('nan'))
        else:
            previous=float(days.close.iloc[j-1])
            true_ranges.append(max(row.high-row.low,abs(row.high-previous),abs(row.low-previous)))
    tr_series=pd.Series(true_ranges,dtype=float)
    rolls14=tr_series.rolling(14).mean();rolls20=tr_series.rolling(20).mean()
    volume20=days.volume.rolling(20).sum();count20=days.nbar.rolling(20).sum()
    median20=days.volume.rolling(20).median()
    for date in dates:
        k=bisect_left(history,date);p=r3=cprev=float('nan')
        if k:
            h,l,c=(float(days.iloc[k-1][key]) for key in ('high','low','close'))
            p=((h+l)+c)/3.;r3=h+2.*(p-l);cprev=c
        a14=float(rolls14.iloc[k-1]) if k>=15 else float('nan')
        a20=float(rolls20.iloc[k-1]) if k>=21 else float('nan')
        if k>=20:
            v20=float(volume20.iloc[k-1]/count20.iloc[k-1]);q0=float(median20.iloc[k-1])
        else:v20=q0=float('nan')
        records.append(dict(den=date,P=p,R3=r3,Cprev_day=cprev,A14=a14,A20=a20,Vbar20=v20,Q0=q0,native_history=k))
    return pd.DataFrame(records).set_index('den')


def prepare(raw,ticker='T',common_days=None):
    b=raw.copy().reset_index(drop=True);b['vremya']=pd.to_datetime(b.vremya)
    require(b.vremya.is_monotonic_increasing and b.vremya.is_unique,'unordered/duplicate bars')
    require(len(b)<2 or (np.diff(pd.DatetimeIndex(b.vremya).asi8)>=pd.Timedelta(minutes=10).value).all(),'overlapping bars')
    b['den']=b.vremya.dt.normalize();b['bar']=np.arange(len(b),dtype=np.int64)
    b['decision_time']=b.vremya+pd.Timedelta(minutes=10)
    b['typical']=((b.high+b.low)+b.close)/3.;b['vplus']=np.maximum(b.volume.to_numpy(float),0.)
    std,dn=daily(b);levels=prior_days(dn,list(b.den.drop_duplicates()))
    if common_days is not None:
        for key in ['A20','Q0']:levels[key]=common_days[key].reindex(levels.index)
    for key in ['P','R3','Cprev_day','A14','A20','Vbar20','Q0','native_history']:
        std[key]=levels[key].reindex(pd.DatetimeIndex(std.den)).to_numpy()
    if len(std):
        numerator=(std.typical*std.volume).groupby(std.den).cumsum()
        denominator=std.volume.groupby(std.den).cumsum()
        std['Wstd']=numerator/denominator.where(denominator!=0);std['std_volume']=denominator
    else:
        std['Wstd']=pd.Series(dtype=float);std['std_volume']=pd.Series(dtype=float)
    return dict(bars=b,days=levels,standard=std.reset_index(drop=True),ticker=ticker)


def event_row(ctx,row,strategy):
    level=ctx['days'].loc[row.den]
    for key,minimum in [('A20',21),('Q0',20)]:
        z=float(level[key])
        require(not (math.isinf(z) or z<0 or (row.native_history>=minimum and not math.isfinite(z))), 'corrupt defined common '+key)
    L=float(row.R3 if strategy=='S5' else row.Wstd+.6*row.A14)
    x=[float((row.close-L)/row.A14),float(row.volume/row.Vbar20),
       float((row.close-row.Cprev_day)/row.A14),float((row.close-row.Wstd)/row.A14)]
    encoded=bins(x);minute=row.vremya.hour*60+row.vremya.minute
    window=660<=minute<(1070 if strategy=='S5' else 1020)
    common=all(math.isfinite(z) and z>0 for z in (level.A20,level.Q0))
    reason='READY' if common and window else 'WINDOW' if not window else 'COMMON_NOT_READY'
    return dict(source_id='|'.join(('B0',strategy,ctx['ticker'],row.decision_time.isoformat())),
        ticker=ctx['ticker'],bar=int(row.bar),signal_start=row.vremya,signal_time=row.decision_time,
        signal_date=row.den,L_star=L,A14=float(row.A14),Vbar20=float(row.Vbar20),
        C=float(row.close),volume=float(row.volume),Wstd=float(row.Wstd),
        A20=float(level.A20),Q0=float(level.Q0),source_ready=True,quota_burned=True,
        common_ready=common,feature_ready=True,window_ready=window,
        admission_ready=common and window,admission_reason=reason,X4=x,bins4=encoded)


def generate(ctx,strategy):
    require(strategy in ('S5','S6'),'unknown source strategy')
    std=ctx['standard'];previous_close=float('nan');previous_zone=True
    events=[];states=[];used=set()
    for row in std.itertuples(index=False):
        for key,minimum in [('R3',1),('A14',15),('Vbar20',20)]:
            if row.native_history>=minimum:require(math.isfinite(getattr(row,key)) and getattr(row,key)>=0,'corrupt native '+key)
        if row.std_volume>0:require(math.isfinite(row.Wstd),'corrupt source VWAP')
        ready=all(math.isfinite(z) for z in (row.R3,row.Wstd,row.A14,row.Vbar20)) and row.A14>0 and row.Vbar20>0
        zone=bool(row.close>=row.Wstd+.6*row.A14)
        cross=previous_close<=row.R3<row.close if strategy=='S5' else zone and not previous_zone
        raw_event=bool(cross and math.isfinite(previous_close))
        qualified=bool(raw_event and ready and row.volume>0 and row.volume>=(2. if strategy=='S5' else 3.)*row.Vbar20)
        first=qualified and row.den not in used
        if first:
            used.add(row.den);events.append(event_row(ctx,row,strategy))
        states.append(dict(bar=int(row.bar),signal_time=row.decision_time,signal_date=row.den,
            previous_close=previous_close,previous_zone=previous_zone,zone=zone,
            raw_event=raw_event,source_ready=ready,qualified=qualified,first=first))
        previous_close=float(row.close);previous_zone=zone
    return dict(events=pd.DataFrame(events),aux=dict(native_state=pd.DataFrame(states),source_columns=std.copy()))
