"""Own C110 isolated B0 whole papers, canonical frozen OWN107 monetary reference."""
import json
import numpy as np
import pandas as pd
from c110_independent_clock import next_weekday
from c107_independent_teacher import window_excess,unit_excess
from c110_independent_persist import frame

PAPER_COLUMNS=['source_id','sample_id','namespace','strategy','ticker','signal_time','signal_date',
    'label_end','executed','defined','status','entry_bar','exit_bar','entry_time','exit_time','cap',
    'Y','U','y_exc','utility','utility_ticks','ticks','target_ticks','nominal','rf_cost','window_start',
    'window_end','X4','bins4','L_star','A14','Vbar20','A20','Q0']+[f'x{j}' for j in range(4)]+[f'b{j}' for j in range(4)]


def interval(ctx,event,strategy):
    b=ctx['bars'];times=pd.DatetimeIndex(b.vremya)
    if not event.get('admission_ready',False) or not event.get('feature_ready',True):return None,None,'admission'
    entry=int(times.searchsorted(pd.Timestamp(event['signal_time'])))
    if entry>=len(b):return None,None,'unexecuted'
    time=times[entry]
    if time.normalize()!=pd.Timestamp(event['signal_date']) or time.hour*60+time.minute>=1080:return None,None,'unexecuted'
    if bool(b.iloc[entry].get('zapret_div',False)):return None,None,'div_ban'
    cap=min(next_weekday(time,minute=630 if strategy=='S5' else 610),next_weekday(time,6,600))
    exit=int(times.searchsorted(cap))
    return entry,exit if exit<len(b) else None,'closed' if exit<len(b) else 'right_mark'


def whole_teacher(raw,calendar,rates,entry,exit,full_reference=False):
    method=unit_excess if full_reference else window_excess
    result=method(raw,calendar,rates,entry,exit)
    days=result['days'].copy()
    days['active']=(days.eksp>0).astype(int)
    days['win']=((days.net>0)&(days.eksp>0)).astype(int)
    days['utility']=2*days.win-days.active
    result['U']=int(days.utility.sum());result['days']=days
    return result


def partial_ledger(ctx,entry):
    b=ctx['bars'];idx=np.arange(entry,len(b));x=np.ones(len(idx));old=np.r_[0.,x[:-1]]
    return pd.DataFrame(dict(bar=idx,timestamp=b.vremya.iloc[idx].to_numpy(),old_x=old,x=x,fee=.0005*abs(x-old)))


def paper_row(event,ticker,ctx,entry,exit,status):
    row=dict(event,source_id=event['source_id'],sample_id=event['source_id'],namespace='B0_whole_unit_paper',
        strategy=event['source_id'].split('|')[1],ticker=ticker,label_end=pd.NaT,
        executed=entry is not None,defined=entry is not None,status=status,entry_bar=entry,exit_bar=exit,
        entry_time=pd.NaT,exit_time=pd.NaT,cap=pd.NaT,Y=None,U=None,y_exc=None,utility=None,
        utility_ticks=None,ticks=None,target_ticks=None,nominal=None,rf_cost=None,window_start=None,window_end=None)
    for j in range(4):row[f'x{j}']=event['X4'][j];row[f'b{j}']=event['bins4'][j]
    if entry is not None:
        stamp=pd.Timestamp(ctx['bars'].vremya.iloc[entry]);row['entry_time']=stamp
        row['cap']=min(next_weekday(stamp,minute=630 if row['strategy']=='S5' else 610),next_weekday(stamp,6,600))
    if exit is not None:row['exit_time']=pd.Timestamp(ctx['bars'].vremya.iloc[exit])
    return row


def ledger_evidence(ledger,raw):
    ledger=ledger.copy();ledger['delta_x']=ledger.x-ledger.old_x
    ledger['price']=raw.open.iloc[ledger.bar.to_numpy(dtype=int)].to_numpy()
    ledger['reason']=np.where(ledger.delta_x>0,'paper_entry',np.where(ledger.delta_x<0,'paper_exit','hold'))
    return ledger


def make_papers(contexts,generated,rates,calendar=None,strategy=None):
    if calendar is None:calendar=pd.DatetimeIndex(sorted(set().union(*(set(ctx['bars'].den) for ctx in contexts.values()))))
    samples=[];day_parts=[];ledger_parts=[]
    for ticker,ctx in sorted(contexts.items()):
        events=generated[ticker]['events']
        for event in events.to_dict('records'):
            kind=event['source_id'].split('|')[1]
            if strategy is not None and kind!=strategy:continue
            entry,exit,status=interval(ctx,event,kind)
            row=paper_row(event,ticker,ctx,entry,exit,status)
            if exit is not None:
                value=whole_teacher(ctx['bars'],calendar,rates,entry,exit)
                row.update(label_end=value['label_end'],Y=value['y_exc'],y_exc=value['y_exc'],
                    U=str(value['U']),utility=str(value['U']),utility_ticks=str(1000000*value['U']),
                    target_ticks=str(value['ticks']),ticks=str(value['ticks']),nominal=value['nominal'],
                    rf_cost=value['rf_cost'],window_start=value['window_start'],window_end=value['window_end'])
                days=value['days'].copy();days.insert(0,'sample_id',event['source_id']);days.insert(0,'ticker',ticker)
                day_parts.append(days);ledger=value['ledger'].copy()
            elif entry is not None:ledger=partial_ledger(ctx,entry)
            else:ledger=pd.DataFrame()
            if len(ledger):
                ledger=ledger_evidence(ledger,ctx['bars'])
                ledger.insert(0,'sample_id',event['source_id']);ledger.insert(0,'ticker',ticker);ledger_parts.append(ledger)
            samples.append(row)
    samples=frame(samples,list(dict.fromkeys(PAPER_COLUMNS+[key for row in samples for key in row])))
    if len(samples) and samples.sample_id.duplicated().any():raise ValueError('duplicate paper identity')
    days=pd.concat(day_parts,ignore_index=True) if day_parts else pd.DataFrame(columns=['ticker','sample_id','den'])
    ledger=pd.concat(ledger_parts,ignore_index=True) if ledger_parts else pd.DataFrame(columns=['ticker','sample_id','bar'])
    if days.duplicated(['sample_id','den']).any() or ledger.duplicated(['sample_id','bar']).any():raise ValueError('duplicate compound paper key')
    return dict(samples=samples,paper_days=days,paper_ledger=ledger)
