"""Read-only C110 raw evidence replay, separate from source producer and policies."""
import math
import numpy as np
import pandas as pd

EDGES=((-2.,-1.,-.5,0.,.5,1.,2.),(0.,1.,2.,3.,4.,6.,8.))*2


def fail(ok,message):
    if not ok:raise ValueError(message)


def daily_history(std):
    grouped=std.groupby('day',sort=True)
    daily=grouped.agg(high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),nbar=('bar','size'))
    prior=daily.close.shift();tr=pd.Series(np.maximum(daily.high-daily.low,np.maximum(abs(daily.high-prior),abs(daily.low-prior))),index=daily.index)
    tr.iloc[0]=np.nan
    daily['ATR14']=tr.rolling(14).mean();daily['ATR20']=tr.rolling(20).mean()
    daily['V20']=daily.volume.rolling(20).sum()/daily.nbar.rolling(20).sum()
    daily['Q20']=daily.volume.rolling(20).median()
    return daily


def raw_frame(value):
    raw=value.sort_values('bar').reset_index(drop=True).copy();times=pd.DatetimeIndex(raw.vremya)
    fail(np.array_equal(raw.bar.to_numpy(),np.arange(len(raw))),'missing/repeated raw bar')
    fail(times.is_monotonic_increasing and not times.has_duplicates,'raw time identity')
    fail(not (times.to_series().diff().dropna()<pd.Timedelta(minutes=10)).any(),'overlapping raw bars')
    raw['day']=times.normalize();raw['minute']=times.hour*60+times.minute
    fail(np.isfinite(raw[['open','high','low','close','volume']].to_numpy(float)).all(),'corrupt raw observations')
    fail((raw[['open','high','low','close']]>0).all().all(),'invalid raw price domain')
    native=(times.weekday<5)&(raw.minute>=600)&(raw.minute<1140)
    fail((raw.loc[native,'volume']>=0).all(),'negative native standard volume')
    return raw


def facts(raw):
    std=raw[(raw.day.dt.weekday<5)&raw.minute.between(600,1139)].copy()
    if std.empty:return std,pd.DataFrame(),{}
    daily=daily_history(std);dates=pd.DatetimeIndex(daily.index);history={}
    for day in pd.DatetimeIndex(raw.day.unique()):
        k=int(dates.searchsorted(day));p=daily.iloc[k-1] if k else None
        history[day]=dict(n=k,A14=p.ATR14 if k>=15 else np.nan,A20=p.ATR20 if k>=21 else np.nan,
            Vbar20=p.V20 if k>=20 else np.nan,Q0=p.Q20 if k>=20 else np.nan,
            Cprev=p.close if k else np.nan,R3=p.high+2*((p.high+p.low+p.close)/3-p.low) if k else np.nan)
    typical=((std.high+std.low)+std.close)/3
    numerator=(typical*std.volume).groupby(std.day).cumsum();denominator=std.volume.groupby(std.day).cumsum()
    std['Wstd']=numerator/denominator.where(denominator!=0)
    return std,daily,history


def vector_expected(row,h,level):
    x=[(row.close-level)/h['A14'],row.volume/h['Vbar20'],(row.close-h['Cprev'])/h['A14'],(row.close-row.Wstd)/h['A14']]
    edges=[(-2.,-1.,-.5,0.,.5,1.,2.),(0.,1.,2.,3.,4.,6.,8.),(-2.,-1.,-.5,0.,.5,1.,2.),(-2.,-1.,-.5,0.,.5,1.,2.)]
    fail(all(math.isfinite(v) for v in x),'defined corrupt X4')
    return x,[sum(e<v for e in edge) for v,edge in zip(x,edges)]


def expected_events(raw,strategy,ticker):
    std,daily,history=facts(raw);previous_close=np.nan;previous_zone=True;used=set();events=[]
    for row in std.itertuples(index=False):
        h=history[row.day];zone=bool(row.close>=row.Wstd+.6*h['A14'])
        crossing=bool(previous_close<=h['R3']<row.close) if strategy=='S5' else zone and not previous_zone
        previous_close=row.close;previous_zone=zone
        ready=all(math.isfinite(h[k]) for k in ('A14','Vbar20','R3')) and math.isfinite(row.Wstd) and h['A14']>0 and h['Vbar20']>0
        if not (ready and crossing and row.volume>0 and row.volume>=(2 if strategy=='S5' else 3)*h['Vbar20']) or row.day in used:continue
        used.add(row.day);level=h['R3'] if strategy=='S5' else row.Wstd+.6*h['A14']
        x,bin4=vector_expected(row,h,level);window=660<=row.minute<(1070 if strategy=='S5' else 1020)
        common=math.isfinite(h['A20']) and math.isfinite(h['Q0']) and h['A20']>0 and h['Q0']>0
        stamp=row.vremya+pd.Timedelta(minutes=10)
        event=dict(source_id=f'B0|{strategy}|{ticker}|{stamp.isoformat()}',ticker=ticker,strategy=strategy,
            bar=int(row.bar),signal_start=row.vremya,signal_time=stamp,signal_date=row.day,
            source_ready=True,quota_burned=True,common_ready=common,admission_ready=window and common,
            reason='window' if not window else 'ready' if common else 'NO_FEATURE',L_star=level,A14=h['A14'],
            Vbar20=h['Vbar20'],C=row.close,volume=row.volume,Wstd=row.Wstd,A20=h['A20'],Q0=h['Q0'])
        event.update({f'x{j}':x[j] for j in range(4)});event.update({f'b{j}':bin4[j] for j in range(4)})
        events.append(event)
    return events


def equal(actual,expected,label):
    if isinstance(expected,(float,np.floating)):
        fail((pd.isna(expected) and pd.isna(actual)) or float(actual)==float(expected),'raw feature mismatch '+label)
    elif isinstance(expected,pd.Timestamp):fail(pd.Timestamp(actual)==expected,'raw timestamp mismatch '+label)
    else:fail(actual==expected,'raw evidence mismatch '+label)


def verify_candidate_units(positions):
    fail(np.isin(positions.position.to_numpy(float),[0.,1.]).all(),'candidate must be exact binary unit')
    warm=pd.to_datetime(positions.vremya).dt.year<2015
    fail((positions.loc[warm,'position']==0).all(),'actual warmup positions forbidden')


def native_tables(tables,raw,ticker):
    std,_,history=facts(raw)
    actual=tables['source_native'];actual=actual[actual.ticker==ticker].sort_values('bar')
    fail(np.array_equal(actual.bar.to_numpy(),std.bar.to_numpy()),'native full standard coverage mismatch')
    for wanted,seen in zip(std.itertuples(index=False),actual.to_dict('records')):
        h=history[wanted.day]
        for key in ('A14','Vbar20','R3'):equal(seen[key],h[key],key)
        equal(seen['Wstd'],wanted.Wstd,'Wstd')
    common=tables['source_common'];common=common[common.ticker==ticker].sort_values('den')
    fail(np.array_equal(pd.to_datetime(common.den),pd.DatetimeIndex(sorted(history))),'common raw-date history coverage mismatch')
    for row in common.to_dict('records'):
        h=history[pd.Timestamp(row['den'])]
        for key in ('A20','Q0'):equal(row[key],h[key],key)
        fail(row['A20_defined']==(h['n']>=21) and row['Q0_defined']==(h['n']>=20),'common feature definition flags mismatch')


def verify(tables,strategy,inventory=None):
    positions=tables['positions'];events=tables['events'];fail(not events.source_id.duplicated().any(),'duplicate source ID')
    verify_candidate_units(positions)
    tickers=sorted(positions.ticker.unique());fail(len(tickers)==17,'fixed17 raw evidence required')
    raw={};count=0
    for ticker,part in positions.groupby('ticker',sort=True):
        value=raw_frame(part);raw[ticker]=value
        native_tables(tables,value,ticker)
        if inventory is not None:
            import hashlib
            times=pd.DatetimeIndex(value.vremya).asi8.astype('<i8').tobytes()
            fail(inventory[ticker]['rows']==len(value),'raw row inventory mismatch')
            fail(inventory[ticker]['time_sha256']==hashlib.sha256(times).hexdigest(),'raw timestamp inventory mismatch')
        expected=expected_events(value,strategy,ticker);actual=events[events.ticker==ticker].sort_values('bar')
        fail(len(actual)==len(expected),'source burns omitted or duplicated')
        for observed,wanted in zip(actual.to_dict('records'),expected):
            for key,number in wanted.items():equal(observed[key],number,f'{ticker}/{wanted["bar"]}/{key}')
        count+=len(expected)
    fail(set(events.ticker.unique()).issubset(tickers),'unknown event ticker')
    return dict(raw=raw,source_events=count)
