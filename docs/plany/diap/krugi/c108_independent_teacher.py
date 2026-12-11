"""Own C108 isolated-day/pair teacher; no author labels or per-node market runs."""
import math
import numpy as np
import pandas as pd
from c108_independent_fit import ticks


def prepare(raw,calendar,rates):
    times=pd.DatetimeIndex(raw['vremya']);dates=times.normalize()
    if not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError('unordered own bars')
    calendar=pd.DatetimeIndex(calendar)
    if calendar.has_duplicates or not calendar.is_monotonic_increasing or not dates.isin(calendar).all():
        raise ValueError('invalid global calendar')
    arrays={k:raw[k].to_numpy() for k in raw.columns}
    arrays.update(times=times,dates=dates,calendar=calendar,rates=rates,
        groups={d:np.flatnonzero(dates==d) for d in dates.unique()})
    return arrays


def day_row(source,day,entry,exit):
    calendar=source['calendar'];k=int(calendar.get_loc(day))
    cal=(day-calendar[k-1]).days if k else 1
    rate=float(source['rates'].loc[day]);ix=source['groups'].get(day)
    if not math.isfinite(rate):
        raise ValueError('nonfinite effective rate')
    net=exposure=fee=gap=body=div=0.
    if ix is not None:
        x=((ix>=entry)&(ix<exit)).astype(float);old=((ix>entry)&(ix<=exit)).astype(float)
        opens=source['open'][ix].astype(float);closes=source['close'][ix].astype(float)
        previous=np.array([source['close'][i-1] if i else source['open'][0] for i in ix],float)
        if not np.isfinite(np.r_[opens,closes,previous]).all() or min(opens.min(),closes.min(),previous.min())<=0:
            raise ValueError('invalid financial prices')
        dividends=source['div'][ix].astype(float) if 'div' in source else np.zeros(len(ix))
        pg=old*np.log(opens/previous);pb=x*np.log(closes/opens);dv=.87*old*dividends
        fees=.0005*np.abs(x-old)
        reduce=lambda a:float(np.add.reduceat(a,[0])[0])
        net=reduce((pg+dv)+pb)-reduce(fees)
        exposure=max(float(np.mean(abs(x))),float(abs(old[0])))
        fee,gap,body,div=map(reduce,(fees,pg,pb,dv))
    rf=(rate/365)*cal;cost=exposure*rf
    return dict(den=day,net=net,eksp=exposure,calendar_gap=cal,annual_rate=rate,
        rf_unit=rf,rf_cost=cost,excess=net-cost,fee=fee,price_gap=gap,price_body=body,dividend=div)


def totals(rows):
    nominal=duration=cost=excess=0.
    for r in rows:
        nominal+=r['net'];duration+=r['eksp']*r['calendar_gap']
        cost+=r['rf_cost'];excess+=r['excess']
    return dict(N=nominal,D=duration,rf_cost=cost,y_exc=excess)


def campaign(source,entry,exit,horizon=None):
    n=len(source['times'])
    if not 0<=entry<exit<n:
        raise ValueError('observed entry/exit required')
    dates=source['dates'];first,last=dates[entry],dates[exit if horizon is None else horizon]
    selected=source['calendar'][(source['calendar']>=first)&(source['calendar']<=last)]
    rows=[day_row(source,d,entry,exit) for d in selected]
    return dict(**totals(rows),days=rows,label_end=dates[exit]+pd.Timedelta(days=1),
        entry_bar=entry,exit_bar=exit)


def paired(source,keep,node_exit):
    entry,exit=keep['entry_bar'],keep['exit_bar'];day=source['dates'][node_exit]
    if not entry<node_exit<=exit:
        raise ValueError('EXIT must follow common entry and not follow KEEP')
    rows=[]
    for r in keep['days']:
        if r['den']<day:
            rows.append(dict(r))
        elif r['den']==day:
            rows.append(day_row(source,day,entry,node_exit))
        else:
            zero=dict(r)
            for key in ('net','eksp','rf_cost','excess','fee','price_gap','price_body','dividend'):
                zero[key]=0.
            rows.append(zero)
    alternative=dict(**totals(rows),days=rows,entry_bar=entry,exit_bar=node_exit,
                     label_end=keep['label_end'])
    y=float(keep['y_exc']-alternative['y_exc'])
    return dict(keep=keep,exit=alternative,y_cont=y,ticks=ticks(y,'CONT'),
                label_end=keep['label_end'])


def policy_exit(raw,entry,lower,target,holding):
    times=pd.DatetimeIndex(raw['vremya']);date=times[entry].normalize()
    deadline=min(date+pd.offsets.BDay(holding)+pd.Timedelta(hours=18),
                 date+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    pending=False
    for i in range(entry,len(raw)):
        if times[i]>=deadline or pending:
            return i,deadline
        if float(raw['volume'].iloc[i])>0 and (float(raw['close'].iloc[i])<=lower or float(raw['close'].iloc[i])>=target):
            pending=True
    return None,deadline


def node_indices(source,entry,exit,deadline,lower,target):
    times=source['times'];date=times[entry].normalize();result=[]
    for i in range(entry,exit):
        end=times[i]+pd.Timedelta(minutes=10);day=times[i].normalize()
        allowed=(13<=end.hour<=17) if day==date else (12<=end.hour<=17)
        if not allowed or end.minute or times[i].minute!=50 or end<=times[entry] or float(source['volume'][i])<=0:
            continue
        if end>=deadline or float(source['close'][i])<=lower or float(source['close'][i])>=target:
            continue
        result.append(i)
    return result
