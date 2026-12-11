"""Own C110 next-open/cap/B0/volume-clock execution, source supplied separately."""
import math
import numpy as np
import pandas as pd
from c110_independent_clock import campaign,observe_open,observe_close
from c110_independent_models import predict


def score(event,centre,models,parameter):
    if not event.get('feature_ready',True):return dict(mode='NO_FEATURE',accepted=False)
    if centre.endswith('3'):return dict(mode='DETERMINISTIC',accepted=True)
    if centre.startswith('B0') or centre.endswith('0'):return dict(mode='B0',accepted=True)
    year=pd.Timestamp(event['signal_time']).year
    available=models.get(centre,models) if models is not None else {}
    if year not in available:raise ValueError('scheduled snapshot missing')
    snapshot=available[year]
    if pd.Timestamp(snapshot['cutoff'])!=pd.Timestamp(year=year,month=1,day=1):raise ValueError('stale or non-January snapshot')
    result=predict(snapshot,event,parameter if centre.endswith('1') else None)
    result['cutoff']=available[year]['cutoff']
    return result


def table(rows,columns):
    prepared=[]
    for row in rows:
        record=dict(row)
        for key in ('FY','FU','numerator','denominator'):
            if key in record:record[key]=str(record[key])
        prepared.append(record)
    return pd.DataFrame(prepared) if prepared else pd.DataFrame(columns=columns)


def open_step(state,row,centre,parameter,ledger,executions,campaigns):
    old=state['x'];reason=None;active=state['active'];time=row.vremya
    if active is not None and time>=active['cap']:
        reason='cap';state.update(x=0.,pending_exit=None,pending_entry=None)
    elif state['pending_exit'] is not None:
        reason=state['pending_exit'];state.update(x=0.,pending_exit=None)
    if old!=state['x']:
        campaigns.append(dict(active,exit_bar=int(row.bar),exit_time=time,exit_price=float(row.open),exit_reason=reason))
        state.update(active=None,blocked_day=row.den)
    pending=state['pending_entry'];state['pending_entry']=None
    if pending is not None and state['x']==0:
        event,decision=pending
        allowed=(time>=pd.Timestamp(event['signal_time']) and row.den==pd.Timestamp(event['signal_date'])
            and time.hour*60+time.minute<1080 and row.den!=state['blocked_day']
            and not bool(getattr(row,'zapret_div',False)))
        if allowed:
            state.update(x=1.,active=campaign(event,time,int(row.bar),centre,decision['mode'],parameter))
            state['counter']+=1
            state['active'].update(campaign=state['counter'],model_id=decision.get('model_id'),cutoff=decision.get('cutoff'),entry_price=float(row.open))
            reason='entry'
            executions.append(dict(bar=int(row.bar),timestamp=time,source_id=event['source_id'],executed=True,mode=decision['mode'],price=float(row.open)))
        else:executions.append(dict(bar=int(row.bar),timestamp=time,source_id=event['source_id'],executed=False,reason='fill_guard'))
    if state['x']!=old:
        if not math.isfinite(float(row.open)) or row.open<=0:raise ValueError('invalid executed open')
        evidence=state['active'] if state['active'] is not None else active
        identity=state['active']['campaign_id'] if state['active'] is not None else active['campaign_id']
        ledger.append(dict(bar=int(row.bar),timestamp=time,old_x=old,x=state['x'],delta_x=state['x']-old,
            fee=.0005*abs(state['x']-old),price=float(row.open),reason=reason,campaign_id=identity,
            source_id=evidence['source_id'],campaign=evidence['campaign'],mode=evidence['mode'],
            model_id=evidence['model_id'],cutoff=evidence['cutoff'],cap=evidence['cap'],V=evidence['V'],S=evidence['S'],
            accepted=evidence['accepted'],clock_start_date=evidence['clock_start_date']))
    if state['active'] is not None:observe_open(state['active'],time)


def decide(state,row,event,centre,models,parameter,start_year):
    decision=dict(bar=int(row.bar),timestamp=row.decision_time,source_id=event['source_id'],accepted=False,reason='')
    if row.den.year<start_year:decision['reason']='warmup'
    elif state['x']!=0:decision['reason']='occupied'
    elif row.den==state['blocked_day']:decision['reason']='closed_day'
    elif not event.get('admission_ready',False):decision['reason']=event.get('admission_reason','source_guard')
    else:
        scored=score(event,centre,models,parameter);decision.update(scored)
        decision['reason']='intent' if scored['accepted'] else 'prediction_or_feature'
        if scored['accepted']:state['pending_entry']=(event,scored)
    return decision


def simulate(ctx,generated,centre,models=None,start_year=2015,parameter=None):
    b=ctx['bars'];events=generated['events'];lookup={}
    for event in events.to_dict('records'):
        bar=int(event['bar'])
        if bar in lookup:raise ValueError('duplicate event bar')
        lookup[bar]=event
    state=dict(x=0.,active=None,pending_entry=None,pending_exit=None,blocked_day=None,counter=0)
    position=np.zeros(len(b));ledger=[];decisions=[];executions=[];campaigns=[];clock=[];modes=[];instructions=[];campaign_ids=[];pending_codes=[]
    for row in b.itertuples(index=False):
        open_step(state,row,centre,parameter,ledger,executions,campaigns)
        position[row.bar]=state['x'];active=state['active']
        if active is not None:
            release=observe_close(active,row)
            if release is not None:
                state['pending_exit']=release
                instructions.append(dict(source_id=active['source_id'],bar=int(row.bar),decision_time=row.decision_time,target=0,reason=release))
        if row.bar in lookup:
            decision=decide(state,row,lookup[row.bar],centre,models,parameter,start_year)
            decisions.append(decision)
            if decision['accepted']:instructions.append(dict(source_id=decision['source_id'],bar=int(row.bar),decision_time=row.decision_time,target=1,reason='entry'))
        campaign_ids.append(active['campaign'] if active else 0)
        pending_codes.append(1 if state['pending_entry'] is not None else -1 if state['pending_exit'] is not None else 0)
        clock.append(dict(bar=int(row.bar),timestamp=row.decision_time,x=state['x'],
            V=active['V'] if active else 0.,S=active['S'] if active else 0.,
            accepted=active['accepted'] if active else False,
            clock_start_date=active['clock_start_date'] if active else None,
            pending_exit=state['pending_exit'],cap=active['cap'] if active else None))
        modes.append(dict(bar=int(row.bar),timestamp=row.decision_time,mode=active['mode'] if active else 'FLAT',
            source_id=active['source_id'] if active else None,
            model_id=active.get('model_id') if active else None,cutoff=active.get('cutoff') if active else None))
    if state['active'] is not None:campaigns.append(dict(state['active'],exit_bar=None,exit_time=pd.NaT,exit_reason='right_mark'))
    return dict(position=position,positions=pd.DataFrame(dict(bar=np.arange(len(b)),timestamp=b.vremya,position=position,campaign=campaign_ids,pending_after_close=pending_codes)),
        ledger=table(ledger,['bar','timestamp','old_x','x','delta_x','fee','reason','campaign_id']),
        decisions=table(decisions,['bar','timestamp','source_id','accepted','reason']),
        executions=table(ledger,['bar','timestamp','source_id','x','reason']),
        entry_fills=table(executions,['bar','timestamp','source_id','executed','mode','reason']),
        campaigns=table(campaigns,['campaign_id','source_id','entry_time','exit_time','exit_reason']),
        clock=pd.DataFrame(clock),mode_states=pd.DataFrame(modes),
        modes=table([dict(source_id=x['source_id'],entry_bar=x['bar'],timestamp=x['timestamp'],
            mode=x['mode'],model_id=x['model_id'],cutoff=x['cutoff'],cap=x['cap']) for x in ledger if x['reason']=='entry'],
            ['source_id','entry_bar','timestamp','mode','model_id','cutoff','cap']),
        instructions=table(instructions,['source_id','bar','decision_time','target','reason']),events=events.copy())
