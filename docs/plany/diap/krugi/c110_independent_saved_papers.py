"""Read-only own whole-paper interval/ledger/day audit. No source producer or fit."""
import math
import pandas as pd
import numpy as np
from c107_independent_teacher import window_excess
from c110_independent_persist import exact_integer


def fail(ok,message):
    if not ok:raise ValueError(message)


def cap_time(entry,strategy):
    day=entry.normalize()+pd.Timedelta(days=1)
    while day.weekday()>4:day+=pd.Timedelta(days=1)
    return day+pd.Timedelta(minutes=630 if strategy=='S5' else 610)


def groups(frame,columns):
    fail(not frame.duplicated(columns).any(),'duplicate teacher compound ID')
    return {str(key):value for key,value in frame.groupby('sample_id',sort=False)}


def amount(actual,expected,label):
    fail(math.isfinite(float(actual)) and abs(float(actual)-float(expected))<=1e-12,'paper money mismatch '+label)


def verify_closed(paper,raw,days,ledger,calendar,rates,entry,exit):
    value=window_excess(raw,calendar,rates,entry,exit)
    fail(pd.Timestamp(paper.label_end)==value['label_end'],'whole label availability mismatch')
    fail(int(paper.window_start)==value['window_start'] and int(paper.window_end)==value['window_end'],'whole financial context mismatch')
    amount(paper.y_exc,value['y_exc'],'Y');amount(paper.nominal,value['nominal'],'nominal');amount(paper.rf_cost,value['rf_cost'],'RF')
    fail(exact_integer(paper.ticks)==value['ticks'],'rounded/noncanonical target ticks')
    expected=value['days'].sort_values('den');actual=days.sort_values('den')
    fail(len(actual)==len(expected) and np.array_equal(pd.to_datetime(actual.den),pd.to_datetime(expected.den)),'whole global financial days mismatch')
    utility=0
    for wanted,seen in zip(expected.to_dict('records'),actual.to_dict('records')):
        for key in ('net','eksp','calendar_gap','annual_rate','rf_unit','rf_cost','excess','price_gap','price_body','dividend','fee'):amount(seen[key],wanted[key],key)
        active=wanted['eksp']>0;win=active and wanted['net']>0;u=2*int(win)-int(active);utility+=u
        fail(bool(seen['active'])==active and bool(seen['win'])==win and int(seen['utility'])==u,'nominal utility mismatch')
    fail(exact_integer(paper.utility)==utility and exact_integer(paper.utility_ticks)==1000000*utility,'whole utility target mismatch')
    expected_ledger=value['ledger'];actual_ledger=ledger.sort_values('bar')
    fail(np.array_equal(actual_ledger.bar,expected_ledger.bar),'teacher window ledger bars mismatch')
    for key in ('old_x','x','fee'):
        fail(np.array_equal(actual_ledger[key].to_numpy(float),expected_ledger[key].to_numpy(float)),'teacher unit/fee ledger mismatch')
    fail(np.array_equal(pd.to_datetime(actual_ledger.timestamp),pd.to_datetime(expected_ledger.timestamp)),'teacher ledger time mismatch')
    if 'price' in actual_ledger:fail(np.array_equal(actual_ledger.price.to_numpy(float),raw.open.iloc[actual_ledger.bar.to_numpy(int)].to_numpy(float)),'teacher fill price mismatch')


def verify_one(paper,event,raw,day_groups,ledger_groups,calendar,rates):
    for key in ('source_id','ticker','strategy','signal_time'):
        fail(str(getattr(paper,key))==str(event[key]),'paper source identity mismatch '+key)
    for key in [f'x{j}' for j in range(4)]+[f'b{j}' for j in range(4)]:amount(getattr(paper,key),event[key],key)
    fail(paper.namespace=='B0_whole_unit_paper','wrong whole-paper namespace')
    entry=int(event['bar'])+1;times=pd.DatetimeIndex(raw.vremya);allowed=bool(event['admission_ready']) and entry<len(raw)
    if allowed:
        fill=times[entry]
        allowed=(fill>=pd.Timestamp(event['signal_time']) and fill.normalize()==pd.Timestamp(event['signal_date']) and fill.hour<18 and not bool(raw.iloc[entry].get('zapret_div',False)))
    identity=paper.sample_id
    if not allowed:
        fail(pd.isna(paper.entry_bar) and pd.isna(paper.label_end) and pd.isna(paper.y_exc),'unexecuted paper fabricated label')
        fail(identity not in day_groups and identity not in ledger_groups,'unexecuted paper fabricated ledger')
        return False
    cap=cap_time(times[entry],event['strategy']);exit=int(times.searchsorted(cap))
    fail(int(paper.entry_bar)==entry and pd.Timestamp(paper.cap)==cap,'paper next-open/cap mismatch')
    if exit==len(raw):
        fail(pd.isna(paper.exit_bar) and pd.isna(paper.label_end) and pd.isna(paper.y_exc),'right mark fabricated label')
        fail(identity not in day_groups and identity in ledger_groups,'right mark missing partial entry')
        return False
    fail(paper.status=='closed' and int(paper.exit_bar)==exit,'paper recorded exit mismatch')
    fail(identity in day_groups and identity in ledger_groups,'closed whole paper missing evidence')
    verify_closed(paper,raw,day_groups[identity],ledger_groups[identity],calendar,rates,entry,exit)
    return True


def verify(tables,raw):
    papers=tables['samples'];events=tables['events'];days=tables['paper_days'];ledger=tables['paper_ledger']
    fail(not papers.sample_id.duplicated().any(),'duplicate whole-paper support row')
    fail(set(papers.sample_id)==set(events.source_id),'source-to-whole-paper inventory mismatch')
    event_index=events.set_index('source_id').to_dict('index')
    for identity,event in event_index.items():event['source_id']=identity
    day_groups=groups(days,['sample_id','den']);ledger_groups=groups(ledger,['sample_id','bar'])
    fail(set(day_groups).issubset(event_index) and set(ledger_groups).issubset(event_index),'orphan teacher evidence')
    calendar=pd.DatetimeIndex(sorted(set().union(*(set(pd.DatetimeIndex(b.vremya).normalize()) for b in raw.values()))))
    rate=tables['rate'];rates=pd.Series(rate.rate.to_numpy(float),index=pd.DatetimeIndex(rate.date))
    count=0
    for paper in papers.itertuples(index=False):
        count+=int(verify_one(paper,event_index[paper.sample_id],raw[paper.ticker],day_groups,ledger_groups,calendar,rates))
    return dict(whole_closed=count,samples=len(papers),teacher_fit_calls=0)
