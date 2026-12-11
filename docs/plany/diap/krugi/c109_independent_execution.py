"""Own pointwise C109 next-open state machine with exact immutable fit-date IDs."""
import copy
import numpy as np
import pandas as pd
from c109_independent_fit import bin_features,predict_integer
from c109_independent_ridge import predict_ridge
from c109_independent_training import bundle_at,group_for


def _bundle(schedule,ticker,time,name,ablation):
    group=group_for(ticker) if name.endswith('-3') and not ablation else None
    return bundle_at(schedule,time,group)


def _scores(bundle,row):
    if not row['ready'] or not bundle or not bundle['valid']:
        return {},None
    bins=bin_features([[row['x'+str(i)] for i in range(8)]])[0]
    scores={}
    for head,model in bundle['models'].items():
        method=predict_ridge if model['kind']=='ridge' else predict_integer
        scores[head]=method(model,[bins])[0]
    return scores,bins


def _admitted(name,scores,bundle,ablation):
    if not scores:
        return False
    threshold=bundle['parameter'] if name.endswith('-3') else 150000
    if scores['return']<=threshold:
        return False
    return not name.endswith('-2') or ablation or scores['utility']>bundle['parameter']


def _change(state,target,i,time,reason,signal_bar):
    old=state['x']
    if old==target:
        return
    state['ledger'].append(dict(bar=i,timestamp=time,old_x=old,x=target,delta_x=target-old,
        fee=.0005*abs(target-old),reason=reason,signal_bar=signal_bar,campaign=len(state['campaigns']),
        model_id=state['snapshot']['model_id'],fit_cutoff=state['snapshot']['fit_cutoff']))
    state['x']=target
    if target==0:
        state['blocked']=time.normalize();state['pending']=None
        state['campaigns'][-1].update(exit_bar=i,exit_time=time,exit=time,status='closed',exit_reason=reason)


def _open(state,raw,i,bans):
    time=raw['times'][i];day=time.normalize()
    if state['x'] and time>=state['deadline']:
        _change(state,0.,i,time,'cap',-1);return
    pending=state.get('pending')
    if pending is None:
        return
    if pending['kind']=='exit':
        _change(state,0.,i,time,pending['reason'],pending['signal_bar']);return
    state['pending']=None;row=pending['row']
    if day!=pd.Timestamp(row['day']) or time<row['signal_time'] or time>=day+pd.Timedelta(hours=18):
        state['decisions'].append(dict(bar=i,phase='open',action='entry_rejected',signal_bar=row['signal_bar'],
            model_id=pending['bundle']['model_id'],fit_cutoff=pending['bundle']['fit_cutoff']))
        return
    if day in bans or ('zapret_div' in raw and bool(raw['zapret_div'][i])):
        state['decisions'].append(dict(bar=i,phase='open',action='entry_rejected',signal_bar=row['signal_bar'],
            model_id=pending['bundle']['model_id'],fit_cutoff=pending['bundle']['fit_cutoff']))
        return
    h=int(row['deadline_days'])
    deadline=min(day+pd.offsets.BDay(h)+pd.Timedelta(hours=18),
                 day+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    snapshot=pending['bundle']
    campaign=dict(campaign=len(state['campaigns'])+1,entry_bar=i,entry_time=time,entry=time,
        signal_time=row['signal_time'],signal_bar=row['signal_bar'],
        exit_bar=None,exit_time=pd.NaT,exit=pd.NaT,exit_reason=None,status='open',
        lower=float(row['lower']),target=float(row['target']),
        deadline=deadline,cap=deadline,model_year=snapshot['year'],fit_cutoff=snapshot['fit_cutoff'],
        fit_id=snapshot['fit_id'],model_id=snapshot['model_id'],model_sha256=snapshot['model_id'],
        group=snapshot['group'],sample_id=row.get('sample_id'),deadline_days=h)
    campaign.update({head+'_score_ticks':str(score) for head,score in pending['scores'].items()})
    state['campaigns'].append(campaign)
    state.update(deadline=deadline,lower=campaign['lower'],target=campaign['target'],snapshot=snapshot)
    _change(state,1.,i,time,'entry',row['signal_bar'])


def _journal_predictions(state,ticker,time,bundle,scores,bins):
    for head,score in scores.items():
        state['predictions'].append(dict(year=bundle['year'],fit_cutoff=bundle['fit_cutoff'],
            fit_id=bundle['fit_id'],model_id=bundle['model_id'],head=head,role='current_entry',
            group=bundle['group'],
            clock=time,ticker=ticker,score_ticks=str(score),**{'b'+str(j):b for j,b in enumerate(bins)}))


def _close(state,raw,i,ticker,row,schedule,name,ablation):
    time=raw['times'][i]+pd.Timedelta(minutes=10)
    bundle=_bundle(schedule,ticker,time,name,ablation) if row is not None and row['ready'] else None
    scores,bins=_scores(bundle,row) if row is not None else ({},None)
    if scores:
        _journal_predictions(state,ticker,time,bundle,scores,bins)
    positive=float(raw['volume'][i])>0
    forced=state['x'] and positive and (float(raw['close'][i])<=state['lower'] or float(raw['close'][i])>=state['target'])
    if forced:
        state['pending']=dict(kind='exit',signal_bar=i,
            reason='lower' if float(raw['close'][i])<=state['lower'] else 'target')
    if row is None:
        return
    day=pd.Timestamp(row['day']);reason='entry_intent'
    if not row['ready']:
        reason='undefined_features'
    elif not bundle or not bundle['valid']:
        reason='no_fit' if bundle is None else bundle['reason']
    elif not _admitted(name,scores,bundle,ablation):
        reason='forecast_gate'
    elif not row['eligible']:
        reason='guard'
    elif state['x'] or state.get('pending') is not None:
        reason='occupied'
    elif state.get('blocked')==day:
        reason='blocked'
    elif day.year<2015:
        reason='warmup'
    if reason=='entry_intent':
        state['pending']=dict(kind='entry',row=copy.deepcopy(row),bundle=copy.deepcopy(bundle),scores=scores.copy())
    state['decisions'].append(dict(bar=i,phase='close',clock=time,action=reason,
        model_id=None if bundle is None else bundle['model_id'],
        fit_cutoff=pd.NaT if bundle is None else bundle['fit_cutoff'],
        score_ticks=None if not scores else str(scores['return'])))


def execute(frames,opportunities,schedule,name,div_bans=None,*,ablation=False):
    rows=opportunities.to_dict('records') if isinstance(opportunities,pd.DataFrame) else list(opportunities)
    keyed={(r['ticker'],int(r['signal_bar'])):r for r in rows if pd.notna(r['signal_bar'])}
    if len(keyed)!=sum(pd.notna(r['signal_bar']) for r in rows):
        raise ValueError('duplicate own opportunity')
    output={};h=2 if name.endswith('-3') else 3
    for ticker,frame in sorted(frames.items()):
        raw={k:frame[k].to_numpy() for k in frame};raw['times']=pd.DatetimeIndex(frame['vremya'])
        if raw['times'].has_duplicates or not raw['times'].is_monotonic_increasing:
            raise ValueError('invalid own bar clock')
        bans={pd.Timestamp(d).normalize() for d in (div_bans or {}).get(ticker,())}
        state=dict(x=0.,pending=None,blocked=None,campaigns=[],ledger=[],decisions=[],predictions=[])
        positions=np.zeros(len(frame));states=[]
        for i,time in enumerate(raw['times']):
            _open(state,raw,i,bans);positions[i]=state['x']
            row=keyed.get((ticker,i))
            if row is not None and int(row['deadline_days'])!=h:
                raise ValueError('unregistered holding policy')
            _close(state,raw,i,ticker,row,schedule,name,ablation)
            pending=state.get('pending')
            states.append(dict(bar=i,vremya=time,closedtimestamp=time+pd.Timedelta(minutes=10),
                position=state['x'],campaign=len(state['campaigns']) if state['x'] else 0,
                pending=0 if pending is None else 1 if pending['kind']=='entry' else -1))
        output[ticker]=dict(position=positions,ledger=pd.DataFrame(state['ledger']),
            campaigns=pd.DataFrame(state['campaigns']),decisions=pd.DataFrame(state['decisions']),
            states=pd.DataFrame(states),model_predictions=pd.DataFrame(state['predictions']),ranks=pd.DataFrame())
    return output
