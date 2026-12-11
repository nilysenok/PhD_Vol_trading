"""Indexed saved score/admission/physical-transition checks; no strategy or fit call."""
import numpy as np
import pandas as pd
from c109_independent_fit import bin_features,predict_integer
from c109_independent_ridge import predict_ridge
from c109_independent_training import bundle_at,group_for
from c109_independent_saved_models import index_groups
from c109_independent_saved_teacher import passive_exit
from c109_independent_tables import parse_decimal


def _bundle(schedule,ticker,time,name,ablation):
    return bundle_at(schedule,time,group_for(ticker) if name.endswith('-3') and not ablation else None)


def predictions(tables,schedule,name):
    frame=tables['model_predictions'];expected={};bundles={};cache={}
    if frame.duplicated(['clock','ticker','model_id','head']).any():
        raise ValueError('duplicate current-entry prediction')
    observed={(pd.Timestamp(r.clock),r.ticker,r.model_id,r.head):r._asdict() for r in frame.itertuples(index=False)}
    for row in tables['opportunities'].to_dict('records'):
        clock=pd.Timestamp(row['signal_time']);ticker=row['ticker']
        bundle=_bundle(schedule,ticker,clock,name,bool(schedule[0]['ablation'])) if row['ready'] else None
        bundles[(ticker,clock)]=bundle
        if not row['ready'] or bundle is None or not bundle['valid']:
            continue
        bins=tuple(bin_features([[row['x'+str(i)] for i in range(8)]])[0])
        for head,model in bundle['models'].items():
            key=(clock,ticker,bundle['model_id'],head);cached=(bundle['model_id'],head,bins)
            if cached not in cache:
                method=predict_ridge if model['kind']=='ridge' else predict_integer
                cache[cached]=method(model,[bins])[0]
            expected[key]=cache[cached]
            if key not in observed:
                raise ValueError('full valid-ready prediction omitted')
            saved=observed[key]
            if (saved['role']!='current_entry' or saved['year']!=clock.year
                    or pd.Timestamp(saved['fit_cutoff'])!=bundle['fit_cutoff'] or saved['fit_id']!=bundle['fit_id']
                    or tuple(saved['b'+str(i)] for i in range(8))!=bins
                    or parse_decimal(saved['score_ticks'])!=expected[key]):
                raise ValueError('saved current bundle/score/bin role corrupt')
    if set(expected)!=set(observed):
        raise ValueError('unexpected stale/invalid prediction inventory')
    return expected,bundles


def _entry_allowed(row,bundle,scores,name,ablation):
    if not row['ready'] or not row['eligible'] or bundle is None or not bundle['valid']:
        return False
    key=(pd.Timestamp(row['signal_time']),row['ticker'],bundle['model_id'])
    threshold=int(bundle['parameter']) if name.endswith('-3') else 150000
    if scores[key+('return',)]<=threshold:
        return False
    return not name.endswith('-2') or ablation or scores[key+('utility',)]>int(bundle['parameter'])


def verify_actions(tables,schedule,frames,prepared,name):
    scores,bundles=predictions(tables,schedule,name)
    from c109_independent_saved_decisions import verify_decisions
    verify_decisions(tables,frames,prepared,schedule,scores,bundles,name)
    campaigns=index_groups(tables['campaigns'],['ticker']);opps=index_groups(tables['opportunities'],['ticker'])
    states=index_groups(tables['states'],['ticker']);ledger=index_groups(tables['ledger'],['ticker'])
    for ticker,raw in frames.items():
        _stock(raw,ticker,prepared[ticker],opps[ticker],campaigns.get(ticker),
               states.get(ticker),ledger.get(ticker),schedule,scores,bundles,name)


def _stock(raw,ticker,source,opps,campaigns,states,ledger,schedule,scores,bundles,name):
    x=raw.position.to_numpy(float);previous=np.r_[0.,x[:-1]]
    entries=np.flatnonzero((x>0)&(previous==0));exits=np.flatnonzero((x==0)&(previous>0))
    if states is None or len(states)!=len(raw):
        raise ValueError('full actual state inventory omitted')
    states=states.sort_values('bar')
    if states.bar.tolist()!=list(range(len(raw))) or not np.array_equal(states.position.to_numpy(float),x):
        raise ValueError('states disagree with full actual positions')
    records=[] if campaigns is None else campaigns.sort_values('entry_bar').to_dict('records')
    if [int(r['entry_bar']) for r in records]!=entries.tolist():
        raise ValueError('campaign/actual-entry inventory corrupt')
    opportunities={pd.Timestamp(r['signal_time']):r for r in opps.to_dict('records')}
    actual_entry={int(r['entry_bar']):r for r in records}
    ablation=bool(schedule[0]['ablation']);times=source['times']
    first_exit={}
    for e in exits:
        first_exit.setdefault(times[e].normalize(),times[e])
    pending=np.zeros(len(raw),dtype=int)
    for row in opportunities.values():
        signal=row['signal_bar'];clock=pd.Timestamp(row['signal_time'])
        if pd.isna(signal):
            continue
        i=int(signal);bundle=bundles[(ticker,clock)]
        admitted=_entry_allowed(row,bundle,scores,name,ablation) and clock.year>=2015
        if x[i] or first_exit.get(clock.normalize(),pd.Timestamp.max)<=clock:
            admitted=False
        if admitted:
            pending[i]=1
        entry=i+1
        executable=entry<len(times) and times[entry].normalize()==clock.normalize() and times[entry]<clock.normalize()+pd.Timedelta(hours=18)
        if executable and 'zapret_div' in source and source['zapret_div'][entry]:
            executable=False
        if bool(admitted and executable)!=(entry in actual_entry):
            raise ValueError('actual entry omitted/invented from saved score/admission')
    for record in records:
        _campaign(record,ticker,source,opportunities,bundles,exits)
    _states(states,records,entries,x,source,pending)
    transitions=np.flatnonzero(x!=previous)
    if len(transitions)!=(0 if ledger is None else len(ledger)):
        raise ValueError('actual transition ledger omitted/extra')
    if ledger is not None:
        ordered=ledger.sort_values('bar')
        if ordered.bar.tolist()!=transitions.tolist() or not np.array_equal(ordered.fee.to_numpy(float),.0005*abs(x[transitions]-previous[transitions])):
            raise ValueError('actual transition fees/bar IDs corrupt')


def _campaign(record,ticker,source,opportunities,bundles,exits):
    entry=int(record['entry_bar']);signal=pd.Timestamp(record['signal_time']);row=opportunities[signal]
    fit=bundles[(ticker,signal)]
    if (fit is None or not fit['valid'] or record['model_id']!=fit['model_id']
            or pd.Timestamp(record['fit_cutoff'])!=fit['fit_cutoff']):
        raise ValueError('active campaign immutable exact-fit-date snapshot replaced')
    if entry!=int(row['signal_bar'])+1 or record['lower']!=row['lower'] or record['target']!=row['target']:
        raise ValueError('campaign signal/frozen barriers changed')
    expected,cap=passive_exit(source,entry,float(record['lower']),float(record['target']),int(row['deadline_days']))
    j=int(np.searchsorted(exits,entry,side='right'));actual=int(exits[j]) if j<len(exits) else None
    if expected!=actual or pd.Timestamp(record.get('cap',record.get('deadline')))!=cap:
        raise ValueError('actual hard-exit/cap differs from frozen price policy')
    if actual is None:
        if record['status']!='open' or pd.notna(record.get('exit_bar')):
            raise ValueError('right-mark actual campaign falsely closed')
    elif record['status']!='closed' or int(record['exit_bar'])!=actual:
        raise ValueError('actual exit ID/status corrupt')


def _states(states,records,entries,x,source,pending):
    expected_ids=np.searchsorted(entries,np.arange(len(x)),side='right')*(x>0)
    if not np.array_equal(states.campaign.to_numpy(),expected_ids):
        raise ValueError('state active campaign identity corrupt')
    if not pd.DatetimeIndex(states.closedtimestamp).equals(source['times']+pd.Timedelta(minutes=10)):
        raise ValueError('state availability clock changed')
    for record in records:
        e=int(record['entry_bar']);f=int(record['exit_bar']) if pd.notna(record.get('exit_bar')) else len(x)
        ix=np.arange(e,f);price=source['close'][ix];volume=source['volume'][ix]
        forced=(volume>0)&((price<=record['lower'])|(price>=record['target']))
        pending[ix[forced]]=-1
    if not np.array_equal(states.pending.to_numpy(),pending):
        raise ValueError('state next-open intent/pending trace corrupt')
