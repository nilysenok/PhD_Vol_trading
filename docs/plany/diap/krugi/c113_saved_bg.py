"""Arithmetic checks over sealed C113 background-day and schedule witnesses."""
from collections import Counter, defaultdict
from datetime import datetime
import json
import numpy as np
import pandas as pd

from c111_values import decode_int
from c113_training import BG, DAYS, PRED
from c113_metadata import COLUMNS, metadata
from c113_independent_models import checked


def require(condition, reason):
    if not condition:
        raise ValueError('C113 saved '+reason)


def bits(strategy, start, x0, x1):
    return ''.join(str(int(x)) for x in (x1>=4,x0>=.5,
        start.hour*60+start.minute >= (865 if strategy=='S5' else 840),start.weekday()==4))


def stored_calendar(tables, cutoff):
    frames = []
    for name, keys in COLUMNS.items():
        frame = tables[name]
        frames.append(frame.loc[frame[keys[1]] < cutoff, keys])
    return frames


def check_moments(model, records):
    checked(model)
    if model['status']=='COLD':
        return
    n,sums,hist = Counter(), Counter(), defaultdict(Counter)
    for key in model['selected']:
        r = records[key]
        for k in ('*',r.c,r.c+':'+str(r.z)):
            n[k]+=1
            sums[k]+=decode_int(r.Y)
            if ':' not in k:
                hist[k][decode_int(r.W),decode_int(r.A)]+=1
    for k,b in model['buckets'].items():
        require(n[k]==b['n'] and sums[k]==decode_int(b['sum']),'moment mismatch')
        require(hist[k]=={(int(w),int(a)):v for w,a,v in b['joint']},'joint mismatch')


def snapshots(tables,meta,strategy,records):
    models,counts,selected = {},[],set()
    for item in tables['snapshots'].itertuples():
        model = json.loads(item.payload)
        require(item.payload==json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False),'codec')
        require(model['cutoff']==item.cutoff and item.cutoff not in models,'cutoff')
        require(model['strategy']==strategy and model['lam']==100 and model['shift'] is False,'model variant')
        cutoff = pd.Timestamp(item.cutoff)
        require(cutoff.year in meta['policy_years'] and cutoff.month in (1,7)
                and cutoff.day==1 and cutoff==cutoff.normalize(),'noncanonical request')
        projection = metadata(*stored_calendar(tables,cutoff),strategy,cutoff)
        order = []
        for ticker,start,entry,exit_time,end in projection['selected']:
            key = ticker+'|'+start
            r = records[key]
            require((r.ticker,r.start,r.entry,r.exit,r.end)==(ticker,start,entry,exit_time,end),'paper identity')
            order.append(key)
        require(order==model['selected'],'training order')
        selected.update(order)
        counts.append(projection['counts'])
        check_moments(model,records)
        models[item.cutoff]=model
    require(set(records)==selected and meta['support_counts']==counts,'teacher union')
    require(list(models)==sorted(models),'annual ordering')
    for key,n in [('fit_requests',len(models)),('teacher_requests',len(selected)),
                  ('trained_snapshots',sum(m['status']=='VALID' for m in models.values()))]:
        require(type(meta[key]) is int and meta[key]==n,key)
    return models


def inputs(frame):
    times = pd.DatetimeIndex(frame.vremya)
    dates = times.normalize()
    opened,closed = frame.open.to_numpy(float),frame.close.to_numpy(float)
    overnight = np.log(opened/np.r_[opened[0],closed[:-1]])+.87*frame['div'].to_numpy(float)
    return times,dates,overnight,np.log(closed/opened)


def values_for_day(data, day, i, j):
    times,dates,gap,body = data
    left,right = dates.searchsorted(day),dates.searchsorted(day,side='right')
    if left==right:
        return 0.,0.
    idx = np.arange(left,right)
    x = ((idx>=i)&(idx<j)).astype(float)
    prev = ((idx>i)&(idx<=j)).astype(float)
    money = np.add.reduceat(prev*gap[left:right]+x*body[left:right],[0])[0]
    return money-.0005*abs(x-prev).sum(), max(float(x.mean()),prev[0])


def verify_paper(row,data,days,calendar,rates):
    t = data[0]
    i,j = t.get_loc(pd.Timestamp(row.entry)),t.get_loc(pd.Timestamp(row.exit))
    lo,hi = calendar.get_loc(t[i].normalize()),calendar.get_loc(t[j].normalize())
    require(len(days)==hi-lo+1,'incomplete financial dates')
    total = 0.
    w,a = 0,0
    for k,record in enumerate(days,lo):
        day = calendar[k]
        require(record.day==day.isoformat(),'financial date')
        net,e = values_for_day(data,day,i,j)
        rf = e*((rates[day]/365.)*((day-calendar[k-1]).days if k else 1))
        require(np.allclose([record.net,record.eksp,record.rf_cost,record.excess],
            [net,e,rf,net-rf],rtol=0,atol=2e-12),'financial components')
        require(record.excess==record.net-record.rf_cost,'stored excess')
        total += record.excess
        w += int(record.eksp>0 and record.net>0)
        a += int(record.eksp>0)
    require((decode_int(row.Y),decode_int(row.W),decode_int(row.A))==(round(total/1e-8),w,a),'label')


def check_examples(tables,raw,strategy,records):
    native = tables['source_native']
    cols = ['ticker','vremya','R3','Wstd','A14','close','volume','Vbar20','previous_day_close']
    wanted = {(r.ticker,pd.Timestamp(r.start)) for r in records.values()}
    signals = {(v.ticker,v.signal_start) for v in tables['events'].itertuples()}
    selected = native.loc[native.vremya.isin({k[1] for k in wanted}),cols]
    by_time = {(r.ticker,r.vremya):r for r in selected.itertuples() if (r.ticker,r.vremya) in wanted}
    data = {t:inputs(table) for t,table in raw.items()}
    days = defaultdict(list)
    for d in tables['bg_days'].itertuples():
        days[d.id].append(d)
    require(set(days)==set(records),'unexpected day labels')
    calendar = pd.DatetimeIndex(tables['source_calendar'].date)
    rate = tables['rate']
    rates = dict(zip(pd.to_datetime(rate.date),rate.rate))
    for key,r in records.items():
        idx = r.ticker,pd.Timestamp(r.start)
        v = by_time[idx]
        level = v.R3 if strategy=='S5' else v.Wstd+.6*v.A14
        x = ((v.close-level)/v.A14,v.volume/v.Vbar20,(v.close-v.previous_day_close)/v.A14,
             (v.close-v.Wstd)/v.A14)
        require(x==(r.x0,r.x1,r.x2,r.x3) and np.isfinite(x).all(),'background features')
        require(type(r.z) is int and r.z==int(idx in signals),'native interaction')
        require(r.c==bits(strategy,idx[1],*x[:2]),'cell')
        verify_paper(r,data[r.ticker],days[key],calendar,rates)


def verify_examples(tables,meta,raw,strategy):
    for name,cols in [('background',BG),('bg_days',DAYS),('snapshots',['cutoff','payload']),('predictions',PRED)]:
        require(list(tables[name])==cols,'schema '+name)
    rows = tables['background']
    records = {r.id:r for r in rows.itertuples()}
    require(len(records)==len(rows),'duplicate background ID')
    check_examples(tables,raw,strategy,records)
    return snapshots(tables,meta,strategy,records)
