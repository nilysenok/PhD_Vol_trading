"""Independent BG support metadata only; no external I/O, P&L, fits or books."""
import numbers
import math
import numpy as np
import pandas as pd
from c110_independent_source import prepare

TICKERS = ('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR',
           'MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
FIELDS = ('vremya','open','high','low','close','volume','div','zapret_div')
REASONS = ('MISSING','ZERO','WARMUP','UNFILLED','DIV','OPEN','PURGED','SELECTED')


def require(ok,message):
    if not ok:raise ValueError(message)


def slot(strategy,index,day):
    require(strategy in ('S5','S6'),'Unknown strategy')
    require(isinstance(index,numbers.Integral) and not isinstance(index,(bool,np.bool_)) and 0<=index<17,'Bad ticker index')
    require(isinstance(day,pd.Timestamp) and day.tz is None and not pd.isna(day)
        and day==day.normalize() and day.weekday()<5,'Bad slot date')
    modulus=41 if strategy=='S5' else 36
    return day+pd.Timedelta(minutes=660+10*((day.toordinal()+int(index))%modulus))


def prefix(raw,cutoff):
    require(isinstance(raw,pd.DataFrame) and set(FIELDS).issubset(raw),'Missing raw fields')
    times=pd.DatetimeIndex(pd.to_datetime(raw.vremya))
    require(times.tz is None and not times.hasnans,'Bad raw time')
    chosen=(times>=pd.Timestamp('2014-01-01'))&(times<cutoff)
    bounded=raw.loc[chosen,list(FIELDS)].copy().reset_index(drop=True)
    bounded['vremya']=times[chosen]
    require(bounded.vremya.is_unique and bounded.vremya.is_monotonic_increasing,'Duplicate/unordered prefix')
    for key in ('open','high','low','close','volume','div'):
        bounded[key]=bounded[key].astype(float)
        require(np.isfinite(bounded[key]).all(),'Nonfinite prefix '+key)
    require((bounded[['open','high','low','close']]>0).all().all(),'Nonpositive prefix price')
    require((bounded.volume>=0).all(),'Negative prefix volume')
    require(all(isinstance(x,(bool,np.bool_)) for x in bounded.zapret_div),'Nonboolean dividend guard')
    return bounded


def common_ready(context,row):
    for name,history in (('R3',1),('A14',15),('Vbar20',20),('A20',21),('Q0',20)):
        value=float(row[name])
        require(not math.isinf(value) and not (row['native_history']>=history and not math.isfinite(value)), 'Corrupt defined '+name)
        require(not math.isfinite(value) or value>=0,'Negative defined '+name)
    require(not (row['std_volume']>0 and not math.isfinite(row['Wstd'])),'Corrupt defined VWAP')
    needed=('R3','A14','Vbar20','A20','Q0','Wstd','Cprev_day')
    if not all(math.isfinite(float(row[k])) for k in needed):return False
    if not all(float(row[k])>0 for k in ('A14','Vbar20','A20','Q0')):return False
    return True


def outcome(raw,context,start,strategy):
    times=pd.DatetimeIndex(raw.vremya)
    place=int(times.searchsorted(start))
    if place==len(times) or times[place]!=start:return 'MISSING',None
    if raw.volume.iloc[place]==0:return 'ZERO',None
    standard=context['standard'];source=standard.loc[standard.bar==place]
    require(len(source)==1,'Missing own standard context')
    row=source.iloc[0]
    if not common_ready(context,row):return 'WARMUP',None
    level=float(row.R3 if strategy=='S5' else row.Wstd+.6*row.A14)
    features=((row.close-level)/row.A14,row.volume/row.Vbar20,
        (row.close-row.Cprev_day)/row.A14,(row.close-row.Wstd)/row.A14)
    require(np.isfinite(features).all(),'Corrupt defined X4')
    entry=int(times.searchsorted(start+pd.Timedelta(minutes=10)))
    if entry==len(times) or times[entry].normalize()!=start.normalize() or times[entry].hour>=18:return 'UNFILLED',None
    if bool(raw.zapret_div.iloc[entry]):return 'DIV',None
    due=times[entry].normalize()+pd.offsets.BDay(1)+pd.Timedelta(minutes=630 if strategy=='S5' else 610)
    exit_bar=int(times.searchsorted(due))
    if exit_bar==len(times):return 'OPEN',None
    end=times[exit_bar].normalize()+pd.Timedelta(days=1)
    return 'CLOSED',(times[entry],times[exit_bar],end)


def support(basket,strategy,cutoff):
    require(isinstance(basket,dict) and set(basket)==set(TICKERS),'Fixed17 basket required')
    require(strategy in ('S5','S6'),'Unknown strategy')
    require(isinstance(cutoff,pd.Timestamp) and cutoff.tz is None and not pd.isna(cutoff)
        and cutoff==cutoff.normalize() and cutoff.year>=2015 and cutoff.day==1 and cutoff.month in (1,7),'Bad support cutoff')
    dates=pd.bdate_range('2014-01-01',cutoff-pd.Timedelta(days=1))
    counts={key:0 for key in REASONS};selected=[]
    for index,ticker in enumerate(TICKERS):
        raw=prefix(basket[ticker],cutoff)
        context=prepare(raw,ticker) if len(raw) else None
        for day in dates:
            start=slot(strategy,index,day)
            if context is None:reason,ends='MISSING',None
            else:reason,ends=outcome(raw,context,start,strategy)
            if reason=='CLOSED':
                reason='SELECTED' if ends[2]<cutoff else 'PURGED'
                if reason=='SELECTED':selected.append([ticker,start.isoformat(),*[t.isoformat() for t in ends]])
            counts[reason]+=1
    selected.sort(key=lambda r:(r[1],r[0]))
    return dict(strategy=strategy,cutoff=cutoff.isoformat(),tickers=list(TICKERS),selected=selected,
        counts={k:v for k,v in counts.items() if v},N=len(selected),status='VALID' if len(selected)>=1000 else 'COLD')
