"""Projected saved-context support upper bound. No OHLC, target or source calls."""
import math
import numpy as np
import pandas as pd
from c113_independent_support import slot,TICKERS,REASONS,require

RAW={'ticker','vremya','zapret_div'}
NATIVE={'ticker','vremya','volume','source_ready'}
COMMON={'ticker','den','A20','Q0','A20_defined','Q0_defined'}


def table(frame,columns,time,cutoff):
    require(isinstance(frame,pd.DataFrame) and set(frame)==columns,'Projected schema differs')
    require(set(frame.ticker).issubset(TICKERS) and (columns==NATIVE or set(frame.ticker)==set(TICKERS)),'Projected fixed17 differs')
    require(all(type(v) is str for v in frame.ticker),'Ticker must be plain string')
    value=frame.copy(deep=True)
    stamps=pd.DatetimeIndex(pd.to_datetime(value[time]))
    require(stamps.tz is None and not stamps.hasnans,'Projected invalid time')
    require(((stamps>=pd.Timestamp('2014-01-01'))&(stamps<cutoff)).all(),'Outside projected prefix')
    value[time]=stamps
    require(not value.duplicated(['ticker',time]).any(),'Duplicate projected keys')
    for ticker,part in value.groupby('ticker',sort=False):
        require(part[time].is_monotonic_increasing,'Unordered projected prefix')
    return value


def flags(frame,columns):
    for column in columns:
        require(all(isinstance(x,(bool,np.bool_)) for x in frame[column]),'Invalid projected bool '+column)


def context(raw,native,common):
    times=pd.DatetimeIndex(raw.vremya);dates=times.normalize().unique()
    minute=times.hour*60+times.minute
    standard=times[(times.weekday<5)&(minute>=600)&(minute<1140)]
    require(pd.DatetimeIndex(native.vremya).equals(standard),'Incomplete native STANDARD keys')
    require(pd.DatetimeIndex(common.den).equals(dates),'Incomplete common raw dates')
    history=standard.normalize().unique().searchsorted(pd.DatetimeIndex(common.den),side='left')
    for name,bound in (('A20',21),('Q0',20)):
        expected=history>=bound
        require(np.array_equal(common[name+'_defined'].to_numpy(),expected),'Wrong defined history '+name)
        for defined,value in zip(expected,common[name]):
            require(isinstance(value,(int,float,np.number)) and not isinstance(value,(bool,np.bool_)),'Nonnumeric common '+name)
            number=float(value)
            require(not math.isinf(number) and not number<0 and (not defined or math.isfinite(number)),'Corrupt common '+name)
    require(all(isinstance(v,(int,float,np.number)) and not isinstance(v,(bool,np.bool_)) for v in native.volume),'Nonnumeric native volume')
    require(np.isfinite(native.volume.astype(float)).all() and (native.volume.astype(float)>=0).all(),'Invalid native volume')
    return native.set_index('vremya'),common.set_index('den')


def one(raw,native,common,strategy,index,dates,cutoff):
    n,c=context(raw,native,common)
    times=pd.DatetimeIndex(raw.vremya);counts={key:0 for key in REASONS};selected=[]
    for day in dates:
        start=slot(strategy,index,day)
        if start not in n.index:reason='MISSING'
        elif n.loc[start,'volume']==0:reason='ZERO'
        elif not n.loc[start,'source_ready'] or not all(pd.notna(c.loc[day,k]) and c.loc[day,k]>0 for k in ('A20','Q0')):reason='WARMUP'
        else:
            entry=int(times.searchsorted(start+pd.Timedelta(minutes=10)))
            if entry==len(times) or times[entry].normalize()!=day or times[entry].hour>=18:reason='UNFILLED'
            elif raw.zapret_div.iloc[entry]:reason='DIV'
            else:
                due=day+pd.offsets.BDay(1)+pd.Timedelta(minutes=630 if strategy=='S5' else 610)
                exit_bar=int(times.searchsorted(due))
                if exit_bar==len(times):reason='OPEN'
                else:
                    end=times[exit_bar].normalize()+pd.Timedelta(days=1)
                    reason='SELECTED' if end<cutoff else 'PURGED'
                    if reason=='SELECTED':selected.append([str(raw.ticker.iloc[0]),start.isoformat(),times[entry].isoformat(),times[exit_bar].isoformat(),end.isoformat()])
        counts[reason]+=1
    return counts,selected


def metadata(raw,native,common,strategy,cutoff):
    require(strategy in ('S5','S6'),'Unknown projected strategy')
    require(isinstance(cutoff,pd.Timestamp) and cutoff.tz is None and not pd.isna(cutoff)
        and cutoff==cutoff.normalize() and cutoff.year>=2015 and cutoff.day==1 and cutoff.month in (1,7),'Bad projected cutoff')
    raw=table(raw,RAW,'vremya',cutoff);native=table(native,NATIVE,'vremya',cutoff);common=table(common,COMMON,'den',cutoff)
    flags(raw,('zapret_div',));flags(native,('source_ready',));flags(common,('A20_defined','Q0_defined'))
    dates=pd.bdate_range('2014-01-01',cutoff-pd.Timedelta(days=1))
    counts={key:0 for key in REASONS};selected=[]
    for index,ticker in enumerate(TICKERS):
        parts=[table.loc[table.ticker==ticker].reset_index(drop=True) for table in (raw,native,common)]
        values,rows=one(*parts,strategy,index,dates,cutoff)
        for key in counts:counts[key]+=values[key]
        selected.extend(rows)
    selected.sort(key=lambda r:(r[1],r[0]))
    return dict(strategy=strategy,cutoff=cutoff.isoformat(),tickers=list(TICKERS),selected=selected,
        counts={k:v for k,v in counts.items() if v},N=len(selected),status='VALID' if len(selected)>=1000 else 'COLD')
