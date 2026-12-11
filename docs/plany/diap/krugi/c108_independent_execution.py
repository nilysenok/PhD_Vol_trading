"""Own C108 per-stock pointwise executor; no author positions or rank logic."""
import copy
import hashlib
import json
import numpy as np
import pandas as pd
from c108_independent_features import at_time,extend
from c108_independent_training import forecast
from c108_independent_fit import action,bins


def admitted(name,row,heads,rates,margin=150000,ablation=False):
    if not row['ready'] or not row['eligible'] or not heads or not all(f['valid'] for f in heads.values()):
        return False,None
    head=('FRESH' if ablation else 'M1') if name.endswith('-1') else 'N' if name.endswith('-2') else 'FRESH'
    score=forecast(heads,head,extend(row,head))
    if score is None:
        return False,None
    if head=='M1':
        accept=action(head,score,a=row['levels']['A']/row['C'],margin=margin)
    elif head=='N':
        day=row['day']-pd.Timedelta(days=1)
        rate=float(rates.loc[day]) if day in rates.index else None
        if rate is None or not np.isfinite(rate):
            return False,None
        accept=action(head,score,duration=forecast(heads,'D',row['features']),rate=0. if ablation else rate,margin=margin)
    else:
        accept=action(head,score,margin=margin)
    return accept,score


def transition(state,target,i,time,reason,ledger):
    old=state['x']
    if old==target:
        return
    ledger.append(dict(bar=i,timestamp=time,old_x=old,x=target,delta_x=target-old,
        fee=.0005*abs(target-old),reason=reason,campaign=len(state['campaigns'])-1))
    state['x']=target
    if target==0:
        state['blocked']=time.normalize();state['pending']=None
        state['campaigns'][-1].update(exit_bar=i,exit_time=time,status='closed',reason=reason)


def open_bar(state,raw,i,ledger):
    time=pd.Timestamp(raw['vremya'][i]);day=time.normalize()
    if state['x'] and time>=state['deadline']:
        transition(state,0.,i,time,'cap',ledger)
    elif state['x'] and state.get('pending')=='exit':
        transition(state,0.,i,time,state['exit_reason'],ledger)
    elif isinstance(state.get('pending'),dict):
        row=state['pending'];state['pending']=None
        if time<row['signal_time'] or day!=row['day'] or time>=day+pd.Timedelta(hours=18):
            return
        if 'zapret_div' in raw and bool(raw['zapret_div'][i]):
            return
        deadline=min(day+pd.offsets.BDay(row['holding'])+pd.Timedelta(hours=18),
                     day+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
        snapshot=copy.deepcopy(state['models'][day.year]);a=row['Aentry']
        state.update(lower=row['lower'],target=row['target'],deadline=deadline,
            entry_time=time,Aentry=a,snapshot=snapshot,model_year=day.year)
        fingerprint=hashlib.sha256(json.dumps(snapshot,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        state['campaigns'].append(dict(entry_bar=i,entry_time=time,status='open',exit_bar=None,
            exit_time=pd.NaT,lower=row['lower'],target=row['target'],deadline=deadline,
            model_year=day.year,snapshot_sha256=fingerprint))
        transition(state,1.,i,time,'entry',ledger)


def close_bar(state,raw,i,ticker,rows,context,name,predictions,parameter,ablation):
    time=pd.Timestamp(raw['vremya'][i])+pd.Timedelta(minutes=10);day=time.normalize()
    if float(raw['volume'][i])<=0:
        return
    close=float(raw['close'][i])
    if state['x']:
        if close<=state['lower'] or close>=state['target']:
            state.update(pending='exit',exit_reason='price');return
        if not name.endswith('-3') or ablation or state.get('pending') or time>=state['deadline']:
            return
        first=day==state['entry_time'].normalize()
        node=(13<=time.hour<=17) if first else (12<=time.hour<=17)
        if not node or time.minute or time<=state['entry_time']:
            return
        row=at_time(context,time)[ticker];x=extend(row,'CONT',state)
        score=forecast(state['snapshot'],'CONT',x)
        if score is not None:
            predictions.append(dict(ticker=ticker,clock=time,head='CONT',score_ticks=str(score),
                model_year=state['model_year'],role='active_snapshot',bins_json=json.dumps(bins([x],'CONT')[0])))
            if score<=int(parameter or 0):
                state.update(pending='exit',exit_reason='continuation')
        return
    if day.year<2015 or day==state.get('blocked') or day.weekday()>4 or time.hour!=12 or time.minute:
        return
    row=rows.get((ticker,day))
    if row is None:
        return
    heads=state['models'].get(day.year)
    margin=int(parameter or 150000) if not name.endswith('-3') else 150000
    accept,score=admitted(name,row,heads,state['rates'],margin,ablation)
    if score is not None:
        head=('FRESH' if ablation else 'M1') if name.endswith('-1') else 'N' if name.endswith('-2') else 'FRESH'
        predictions.append(dict(ticker=ticker,clock=time,head=head,
            score_ticks=str(score),model_year=day.year,role='entry',bins_json=json.dumps(bins([extend(row,head)],head)[0])))
    if accept:
        state['pending']=row


def execute(market,population,models,name,parameter=None,ablation=False):
    parameter=None if parameter is None else round(float(parameter)/1e-8)
    rows={(r['ticker'],r['day']):r for r in population['opportunities']}
    output={};predictions=[]
    for ticker,frame in sorted(market['bary'].items()):
        raw={k:frame[k].to_numpy() for k in frame.columns};n=len(frame)
        state=dict(x=0.,pending=None,blocked=None,campaigns=[],models=models,rates=market['stavka'])
        position=np.zeros(n);ledger=[];states=[]
        for i in range(n):
            open_bar(state,raw,i,ledger);position[i]=state['x']
            close_bar(state,raw,i,ticker,rows,population['context'],name,predictions,parameter,ablation)
            states.append(dict(ticker=ticker,bar=i,timestamp=pd.Timestamp(raw['vremya'][i])+pd.Timedelta(minutes=10),
                x=state['x'],pending=bool(state.get('pending')),model_year=state.get('model_year')))
        output[ticker]=dict(position=position,ledger=pd.DataFrame(ledger),
            campaigns=pd.DataFrame(state['campaigns']),states=pd.DataFrame(states))
    return output,pd.DataFrame(predictions,columns=['ticker','clock','head','score_ticks','model_year','role','bins_json'])
