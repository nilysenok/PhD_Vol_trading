"""Предсказание расписания только по завершённым прошлым уикендам."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import chtenie


@lru_cache(None)
def calendar(period):
    tags=('full','Y2026') if period=='extended' else (period,)
    observed=set()
    for tag in tags:
        raw,_=chtenie.zagruzit('harj',tag,1)
        observed.update(pd.to_datetime(raw.date).unique())
    return frozenset(pd.Timestamp(d) for d in observed)


def project(dates,h,n,observed):
    lookup={};modes={}
    for day in dates.unique():
        d=pd.Timestamp(day)
        back=(d.weekday()+1)%7 or 7
        sunday=d-pd.Timedelta(days=back)
        all_days=all((sunday-pd.Timedelta(days=7*j) in observed) and
                     (sunday-pd.Timedelta(days=7*j+1) in observed) for j in range(n))
        modes[d]=all_days
        lookup[d]=d+(pd.Timedelta(days=h) if all_days else pd.offsets.BDay(h))
    return dates.map(lookup),dates.map(modes).to_numpy(dtype=bool)


def scale(p,base,cell):
    dates=pd.Index(p.tp.unique()).sort_values()
    end=dates.searchsorted(p.date,side='left')
    start=np.maximum(0,end-252)
    ratio=p.rv/base
    result=np.ones(len(p))
    for label in sorted(cell.dropna().unique()):
        hist=pd.DataFrame({'tp':p.tp,'ratio':ratio.where(cell.eq(label))}).groupby('tp').ratio.agg(['sum','count']).reindex(dates,fill_value=0)
        prefix=np.vstack([np.zeros(2),hist[['sum','count']].to_numpy().cumsum(axis=0)])
        total,n=(prefix[end]-prefix[start]).T
        active=cell.eq(label)&(n>=170)
        result[active]=(total[active]+170)/(n[active]+170)
    return result


def manifest():
    import hashlib
    records=[];date_rows=[]
    for period in ('full','T2019','extended'):
        dates=[d.strftime('%Y-%m-%d') for d in sorted(calendar(period))]
        normalized='\n'.join(dates)+'\n'
        records.append(dict(period=period,n_dates=len(dates),first_date=dates[0],last_date=dates[-1],sha256_dates=hashlib.sha256(normalized.encode()).hexdigest()))
        date_rows.extend(dict(period=period,date=d) for d in dates)
    return {'CALENDAR_MANIFEST':pd.DataFrame(records),'CALENDAR_DATES':pd.DataFrame(date_rows)}
