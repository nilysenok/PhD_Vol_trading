"""Own exhaustive phase/decision completeness from indexed saved causal evidence."""
import numpy as np
import pandas as pd
from c109_independent_saved_models import index_groups,exact


def _same(a,b):
    return bool(pd.isna(a) and pd.isna(b)) or bool(pd.notna(a) and pd.notna(b) and a==b)


def _passes(row,bundle,scores,name,ablation):
    key=(pd.Timestamp(row['signal_time']),row['ticker'],bundle['model_id'])
    margin=int(bundle['parameter']) if name.endswith('-3') else 150000
    passed=scores[key+('return',)]>margin
    return passed and (not name.endswith('-2') or ablation or scores[key+('utility',)]>int(bundle['parameter']))


def _reason(row,bundle,scores,name,ablation,position,blocked):
    if not row['ready']:
        return 'undefined_features'
    if bundle is None or not bundle['valid']:
        return 'no_fit' if bundle is None else bundle['reason']
    if not _passes(row,bundle,scores,name,ablation):
        return 'forecast_gate'
    if not row['eligible']:
        return 'guard'
    if position:
        return 'occupied'
    if blocked:
        return 'blocked'
    return 'warmup' if pd.Timestamp(row['signal_time']).year<2015 else 'entry_intent'


def verify_decisions(tables,frames,prepared,schedule,scores,bundles,name):
    decisions=tables['decisions']
    if not decisions.phase.isin(['close','open']).all():
        raise ValueError('unknown decision phase')
    if decisions.duplicated(['ticker','bar','phase']).any() or not set(decisions.ticker).issubset(frames):
        raise ValueError('duplicate/foreign decision key')
    recorded={(r['ticker'],exact(r['bar']),r['phase']):r for r in decisions.to_dict('records')}
    opportunity=index_groups(tables['opportunities'],['ticker']);expected=set()
    for ticker,raw in frames.items():
        expected|=_stock(ticker,raw,prepared[ticker],opportunity[ticker],recorded,
                         bundles,scores,name,bool(schedule[0]['ablation']))
    if expected!=set(recorded):
        raise ValueError('decision journal omitted or invented a phase/action')


def _stock(ticker,raw,source,opps,recorded,bundles,scores,name,ablation):
    x=raw.position.to_numpy(float);previous=np.r_[0.,x[:-1]]
    exits=np.flatnonzero((x==0)&(previous>0));exit_times=source['times'][exits]
    expected=set()
    for row in opps.to_dict('records'):
        if pd.isna(row['signal_bar']):
            continue
        bar=exact(row['signal_bar']);clock=pd.Timestamp(row['signal_time'])
        before=int(exit_times.searchsorted(clock,side='left'))
        blocked=before>0 and exit_times[before-1].normalize()==clock.normalize()
        bundle=bundles[(ticker,clock)]
        reason=_reason(row,bundle,scores,name,ablation,x[bar],blocked)
        key=(ticker,bar,'close');expected.add(key)
        if key not in recorded:
            raise ValueError('fixed-clock close decision omitted')
        stored=recorded[key]
        if stored['action']!=reason or pd.Timestamp(stored['clock'])!=clock:
            raise ValueError('closed decision differs from current causal phase/score')
        identifier=None if bundle is None else bundle['model_id']
        cutoff=pd.NaT if bundle is None else bundle['fit_cutoff']
        if not _same(stored['model_id'],identifier) or not _same(stored['fit_cutoff'],cutoff):
            raise ValueError('closed decision snapshot omitted/replaced')
        if reason=='entry_intent' and bar+1<len(raw) and not _fill_allowed(row,source,bar+1):
            reject=(ticker,bar+1,'open');expected.add(reject)
            if reject not in recorded:
                raise ValueError('cancelled own-next-open intent lacks rejection journal')
            saved=recorded[reject]
            if saved['action']!='entry_rejected' or exact(saved['signal_bar'])!=bar or saved['model_id']!=identifier:
                raise ValueError('open rejection lost its original signal/snapshot')
    return expected


def _fill_allowed(row,source,bar):
    time=source['times'][bar];day=pd.Timestamp(row['day'])
    if time<row['signal_time'] or time.normalize()!=day or time.hour>=18 or day.year<2015 or day.weekday()>4:
        return False
    return 'zapret_div' not in source or not bool(source['zapret_div'][bar])
