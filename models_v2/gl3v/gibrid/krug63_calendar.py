"""Будние гипотезы и распределение задержки по прошлым сессиям."""
import numpy as np
import pandas as pd
from .krug51_calendar import calendar,project


def holiday_calendar(years):
    holidays=[f'{year}-{month:02d}-{day:02d}' for year in years for month,day in [(1,d) for d in range(1,9)]+[(5,1),(5,9)]]
    return np.busdaycalendar(holidays=np.array(holidays,dtype='datetime64[D]'))


def dates(rows,h,event_record,rule,observed):
    d=rows.date
    if rule=='RHYTHM':q,_=project(d,h,2,observed)
    elif rule=='HOLIDAY':
        years=range(int(d.dt.year.min())-1,max(int(d.dt.year.max()),event_record.year)+2)
        cal=holiday_calendar(years)
        day=d.to_numpy(dtype='datetime64[D]')
        # BDay convention: non-business origin rolls forward and consumes one step.
        business=np.is_busday(day,busdaycal=cal)
        q=pd.Series(pd.to_datetime(np.busday_offset(day,np.where(business,h,h-1),roll='forward',busdaycal=cal)),index=rows.index)
    else:q=d+pd.offsets.BDay(h)
    lag=np.where(d.lt('2023-07-31'),2,1)
    if rule=='HOLIDAY':
        rec=np.full(len(rows),np.datetime64(event_record.date(),'D'))
        cal=holiday_calendar(range(event_record.year-1,event_record.year+2))
        anchor=np.busday_offset(rec,0,roll='backward',busdaycal=cal)
        e=pd.Series(pd.to_datetime(np.busday_offset(anchor,1-lag,busdaycal=cal)),index=rows.index)
    else:
        anchor=pd.offsets.BDay().rollback(event_record)
        e=pd.Series(np.where(lag==2,anchor-pd.offsets.BDay(1),anchor),index=rows.index)
    return q,e


def delay_weights(query_dates,window,observed):
    ordered=pd.DatetimeIndex(sorted(observed))
    if len(ordered)==0:
        out=np.zeros((len(query_dates),8));out[:,0]=1;return out
    anchors=pd.bdate_range(ordered.min(),ordered.max())
    slots=ordered.searchsorted(anchors,side='left')
    valid=slots<len(ordered);anchors=anchors[valid];next_dates=ordered[slots[valid]]
    delays=np.minimum(7,(next_dates-anchors).days)
    onehot=np.eye(8)[delays]
    prefix=np.vstack([np.zeros(8),onehot.cumsum(axis=0)])
    # Complete anchors only: the observed next session is strictly before query date.
    end=next_dates.searchsorted(query_dates,side='left');begin=np.maximum(0,end-window)
    counts=prefix[end]-prefix[begin];counts[:,0]+=8
    return counts/counts.sum(axis=1,keepdims=True)
