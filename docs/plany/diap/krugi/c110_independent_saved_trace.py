"""Saved C110 decisions/fills/clock invariants. No producer, source generator or fit."""
import math
import pandas as pd
import numpy as np
from c110_independent_persist import exact_integer


def fail(ok,message):
    if not ok:raise ValueError(message)


def deadline(time,name):
    day=time.normalize()+pd.Timedelta(days=1)
    while day.weekday()>4:day+=pd.Timedelta(days=1)
    return day+pd.Timedelta(minutes=1080 if name.endswith('3') else 630 if name[:2]=='S5' else 610)


def prediction(snapshot,event):
    if snapshot['status']=='COLD_TRAIN':return True,'COLD_B0',{}
    if snapshot['kind']==1:
        outputs=[]
        for key in ('Y','U'):
            model=snapshot['model'][key];total=model['f0']
            for tree in model['trees']:
                node=tree
                while 'leaf' not in node:node=node['left'] if int(event[f'b{node["feature"]}'])<=node['boundary'] else node['right']
                total+=node['leaf']
            outputs.append(total)
        return outputs[0]>150000 and outputs[1]>0,'VALID_PAIR',dict(FY=outputs[0],FU=outputs[1])
    model=snapshot['model'];cell=f'{int(event["x1"]>=4)},{int(event["x0"]>=.5)}'
    key=event['ticker']+'|'+cell.replace(',','|');n,d=model['theta'].get(key,model['cell_prior'][cell])
    return n>150000*d,'VALID_SHRINK',dict(numerator=n,denominator=d)


def decision(row,event,position,closed_day,snapshots,name):
    day=pd.Timestamp(event['signal_date']);eligible=day.year>=2015 and position==0 and day!=closed_day and bool(event['admission_ready'])
    expected=False;mode=None;values={}
    if eligible:
        if name.endswith('3'):expected,mode=True,'DETERMINISTIC'
        else:
            fail(day.year in snapshots,'missing current annual model')
            snapshot=snapshots[day.year];expected,mode,values=prediction(snapshot,event)
            fail(row['model_id']==snapshot['model_id'] and pd.Timestamp(row['cutoff'])==pd.Timestamp(snapshot['cutoff']),'decision frozen snapshot mismatch')
    fail(bool(row['accepted'])==expected,'recorded policy decision mismatch')
    if mode is not None:fail(row['mode']==mode,'recorded decision mode mismatch')
    for key,value in values.items():fail(exact_integer(row[key])==value,'recorded exact prediction mismatch')
    return expected


def clock_step(state,row):
    if row.day<=state['entry_day']:return None
    if state['clock_start'] is None:state['clock_start']=row.day
    price=((row.high+row.low)+row.close)/3
    fail(all(math.isfinite(float(v)) for v in (row.volume,price,row.close)),'corrupt postentry clock observation')
    if row.volume<=0:return None
    state['V']+=float(row.volume);state['S']+=price*float(row.volume)
    fail(math.isfinite(state['V']) and math.isfinite(state['S']),'clock overflow')
    if state['accepted']:
        return 'failure' if row.close<state['L'] else 'volume_release' if state['V']>=2*state['q'] else None
    if state['V']<state['q']:return None
    if row.close>=state['L'] and state['S']/state['V']>=state['L']:
        state['accepted']=True;return None
    return 'acceptance_failure'


def same(a,b,label):
    fail((pd.isna(a) and pd.isna(b)) or a==b,'entry-frozen metadata mismatch '+label)


def entry_state(fill,event,prior,row,name):
    state=dict(entry_day=row.day,entry_bar=row.bar,entry_time=row.vremya,cap=deadline(row.vremya,name),
        L=float(event['L_star']),q=.1*float(event['Q0']),V=0.,S=0.,accepted=False,clock_start=None,
        source_id=event['source_id'],mode=prior['mode'],model_id=prior.get('model_id'),cutoff=prior.get('cutoff'))
    return state


def mode_evidence(row,mode,state):
    wanted=dict(entry_bar=row.bar,timestamp=row.vremya,cap=state['cap'],mode=state['mode'],
        model_id=state['model_id'],cutoff=state['cutoff'])
    for key,value in wanted.items():same(mode[key],value,'entry-mode '+key)


def frozen_state(frame,bar,state):
    expected=dict(mode='FLAT' if state is None else state['mode'],source_id=None if state is None else state['source_id'],
        model_id=None if state is None else state['model_id'],cutoff=None if state is None else state['cutoff'])
    for key,value in expected.items():same(frame.loc[bar,key],value,'active '+key)


def one(raw,tables,ticker,name,snapshots):
    event_rows=tables['events'];events={int(r['bar']):r for r in event_rows[event_rows.ticker==ticker].to_dict('records')}
    decisions=tables['decisions'];decisions=decisions[decisions.ticker==ticker]
    fail(not decisions.source_id.duplicated().any() and set(decisions.source_id)=={e['source_id'] for e in events.values()},'decision source coverage mismatch')
    decisions=decisions.set_index('source_id').to_dict('index')
    fills=tables['executions'];fills=fills[fills.ticker==ticker]
    fail(not fills.bar.duplicated().any(),'duplicate own fill bar')
    fills=fills.set_index('bar').to_dict('index');modes=tables['modes'];modes=modes[modes.ticker==ticker]
    fail(not modes.source_id.duplicated().any(),'duplicate entry mode identity');mode_index=modes.set_index('source_id').to_dict('index')
    mode_states=tables['mode_states'];mode_states=mode_states[mode_states.ticker==ticker].sort_values('bar')
    fail(np.array_equal(mode_states.bar.to_numpy(),np.arange(len(raw))),'frozen state full-grid coverage');mode_states=mode_states.set_index('bar')
    clocks=tables['clock'];clocks=clocks[clocks.ticker==ticker].sort_values('bar')
    fail(np.array_equal(clocks.bar.to_numpy(),np.arange(len(raw))),'clock full-grid coverage mismatch')
    clocks=clocks.set_index('bar').to_dict('index');active=None;pending=None;pending_entry=None;closed=None;x=0.;entry_ids=[]
    for row in raw.itertuples(index=False):
        expected_reason=None;fill=fills.get(row.bar);old=x;previous=active
        if pending_entry is not None:
            allowed=(row.vremya>=pd.Timestamp(pending_entry['signal_time']) and row.day==pd.Timestamp(pending_entry['signal_date']) and row.vremya.hour<18 and row.day!=closed and not bool(getattr(row,'zapret_div',False)))
            fail((fill is not None and fill['x']==1) if allowed else fill is None,'selected next-open entry omitted/forbidden')
            pending_entry=None
        if active is not None and row.vremya>=active['cap']:expected_reason='cap'
        elif active is not None and pending is not None:expected_reason=pending
        if expected_reason:
            fail(fill is not None and fill['x']==0 and fill['reason']==expected_reason,'required next-open exit omitted/wrong')
            active=None;closed=row.day;x=0.;pending=None
        elif fill is not None:
            fail(x==0 and fill['x']==1 and fill['reason']=='entry','unexpected recorded fill')
            event=events.get(row.bar-1);fail(event is not None,'entry lacks immediately preceding source')
            prior=decisions[event['source_id']];fail(bool(prior['accepted']),'unselected source entered')
            fail(row.vremya>=pd.Timestamp(event['signal_time']) and row.day==pd.Timestamp(event['signal_date']) and row.vremya.hour<18 and row.day.year>=2015 and row.day!=closed and not bool(getattr(row,'zapret_div',False)),'entry fill guards violated')
            active=entry_state(fill,event,prior,row,name);x=1.;entry_ids.append(event['source_id'])
            fail(event['source_id'] in mode_index,'missing entry mode record');mode_evidence(row,mode_index[event['source_id']],active)
        if fill is not None:
            evidence=active if x else previous
            for key in ('source_id','mode','model_id','cutoff','cap'):same(fill[key],evidence[key],'fill '+key)
            fail(float(fill['old_x'])==old and float(fill['delta_x'])==x-old,'fill signed turnover mismatch')
            fail(float(fill['fee'])==.0005 and float(fill['price'])==row.open,'unit fill price/commission mismatch')
        fail(row.position==x,'persisted actual positions/fills mismatch')
        frozen_state(mode_states,row.bar,active)
        if active is not None:
            if name.endswith('3'):pending=clock_step(active,row)
        clock=clocks[row.bar]
        for key in ('V','S'):fail(float(clock[key])==(active[key] if active else 0.),'persisted clock sum mismatch')
        fail(bool(clock['accepted'])==(active['accepted'] if active else False),'persisted clock acceptance mismatch')
        if row.bar in events:
            event=events[row.bar]
            if decision(decisions[event['source_id']],event,x,closed,snapshots,name):pending_entry=event
    fail(modes.source_id.tolist()==entry_ids,'entry mode inventory mismatch')
    return len(fills)


def verify(tables,raw,snapshots,name):
    trace=tables['trace_positions'];fills=0
    keys=['ticker','bar','timestamp','old_x','x','delta_x','fee','source_id','reason']
    left=tables['ledger'][keys].sort_values(['ticker','bar']).reset_index(drop=True)
    right=tables['executions'][keys].sort_values(['ticker','bar']).reset_index(drop=True)
    fail(left.equals(right),'financial ledger and executed journal differ')
    for ticker,frame in raw.items():
        expected=trace[trace.ticker==ticker].sort_values('bar')
        fail(np.array_equal(expected.bar.to_numpy(),frame.bar.to_numpy()) and np.array_equal(expected.position.to_numpy(),frame.position.to_numpy()),'position trace raw membership mismatch')
        fills+=one(frame,tables,ticker,name,snapshots)
    return dict(executed_transitions=fills,policy_fit_calls=0)
