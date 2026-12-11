"""Pure C1068/14 production-shaped evidence, no strategy/history calls."""
import copy
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from c105_independent_fixture import tables as money_tables,provenance as rate_provenance


def nominal_source():
    return pd.Series([.055,.07,.075,.08,.095,.105,.17,.17,.11],index=pd.to_datetime([
        '2014-01-01','2014-03-03','2014-04-25','2014-07-25','2014-11-05','2014-12-11','2014-12-16','2015-01-01','2015-12-30']),dtype='float64')


def trace(view,mixture):
    t = view['tables'];p = t['positions']
    actual = p[['ticker','bar']].assign(timestamp=pd.to_datetime(p.vremya),den=p.den,position=p.position)
    directives = actual[['ticker','bar','timestamp','position']].assign(kind='HOLD',executed=False,
        old_position=0.,campaign_id=None,source_id=None,entry_time=pd.NaT,signal_time=pd.NaT,
        signal_start=pd.NaT,signal_date=pd.NaT,cap=pd.NaT,positive_signal=False,entry_eligible=False)
    events = pd.DataFrame(columns=['ticker','source_id','bar','signal_time','signal_date','price_guard'])
    t.update(events=events,decisions=pd.DataFrame(),ledger=pd.DataFrame(),campaigns=pd.DataFrame(),trace_positions=actual)
    if mixture:
        dates = pd.DatetimeIndex(p.den.unique()).sort_values()
        a = pd.DataFrame(dict(day=dates,cutoff=dates,G1=0.,G2=0.,a0=1/3,a1=1/3,a2=1/3,n1=0,n2=0,
                              selected1=['[]']*len(dates),selected2=['[]']*len(dates)))
        t.update(masks=actual[['ticker','bar','timestamp']].assign(participant1=None,participant2=None,
                blocked_day=pd.NaT,a0=1/3,a1=1/3,a2=1/3),participation=pd.DataFrame(),netting=pd.DataFrame(),global_alpha=a,
                 alpha=pd.concat([a.assign(ticker=ticker) for ticker in p.ticker.unique()],ignore_index=True))
        for n in (1,2):
            t[f'expert{n}_positions'] = actual.copy();t[f'expert{n}_directives'] = directives.copy()
            t[f'expert{n}_campaigns'] = pd.DataFrame();t[f'expert{n}_events'] = events.copy()
            t[f'expert{n}_ledger'] = pd.DataFrame(columns=['ticker','bar','timestamp','old_x','x','delta_x','fee','price','campaign_id','execution_id'])
    else:
        t.update(shadow_positions=actual.copy(),shadow_ledger=pd.DataFrame(),shadow_campaigns=pd.DataFrame(),
                 shadow_directives=directives.copy(),directives=directives.copy(),shadow_events=events.copy())
    return view


def payloads(tmp,monkeypatch,nominal):
    from c104_artifacts import file_sha
    prepared,metric,sources = money_tables(monkeypatch,nominal)
    for kind in ('base','adjusted'):
        s = sources['rate_'+kind+'_nominal'];dates = pd.date_range('2014-01-01','2021-12-30')
        sources['rate_'+kind+'_calendar'] = s.reindex(s.index.union(dates)).ffill().reindex(dates)
    for label,view in prepared.items():
        rate = sources['rate_base_calendar' if label=='original' else 'rate_adjusted_calendar']
        view['tables']['rate'] = pd.DataFrame(dict(date=rate.index,rate=rate.to_numpy()))
        view['market']['c105_rate_evidence'] = {k:sources[k] for k in ('rate_base_nominal','rate_adjusted_nominal','rate_base_calendar','rate_adjusted_calendar')}
        importlib.import_module('c106_book').rate_evidence(view)
    record = rate_provenance(tmp,sources);record['round']='C106'
    root = Path(__file__).resolve().parents[4];card = root/'docs/plany/diap/kartochki/C106.md'
    record['contract_sha256'][str(card.relative_to(root))] = file_sha(card)
    return prepared,metric,record


def damage(name,payload,scores,wanted,view,kind):
    if name!=wanted:return
    t = payload['views'][view]['tables']
    if kind=='empty':scores[view]={}
    elif kind=='partial':del scores[view]['sharpe_ew']
    elif kind=='shadow_drop':t['shadow_positions']=t['shadow_positions'].iloc[:-1]
    elif kind=='directives_drop':t['shadow_directives']=t['shadow_directives'].iloc[:-1]
    elif kind=='mask_drop':t['masks']=t['masks'].iloc[:-1]
    elif kind=='expert_drop':t['expert1_directives']=t['expert1_directives'].iloc[:-1]
    elif kind=='alpha_drop':t['global_alpha']=t['global_alpha'].iloc[:-1]
    elif kind=='alpha_bad':t['masks'].loc[0,'a1']=.9
    elif kind=='phantom_participant':t['masks'].loc[0,'participant1']='old-rejected'
    elif kind=='coherent_wrong_score':
        import math
        g=math.log(3.);ex=[math.exp(-g),1.,math.exp(-g)];den=(ex[0]+ex[1])+ex[2];weights=[v/den for v in ex]
        t['global_alpha']['G1']=g
        for key in ('global_alpha','alpha','masks'):t[key].loc[:,['a0','a1','a2']]=weights
    elif kind=='ledger_missing':del t['expert1_ledger']
    elif kind=='trace_money':t['trace_positions'].loc[0,'position']=.5
    else:raise ValueError(kind)


def production(tmp,monkeypatch,nominal,bad=None):
    from c104_artifacts import RunStore
    from c104_reproduce import archive_sources
    from c106_spec import GOALS,NAMES
    prepared,metric,record = payloads(tmp,monkeypatch,nominal)
    store = RunStore(tmp/'run',record);archive_sources(store,record,record['authorization'])
    result = dict(names=NAMES,centres={},controls={})
    fixed = importlib.import_module('c104_book').VIEW_NAMES
    for name in ['control_S5','control_S6']+list(NAMES):
        s = name[-2:] if name.startswith('control') else name[:2]
        views = fixed if name.startswith('control') else ('primary',)
        payload = dict(views={v:copy.deepcopy(prepared['original' if v.startswith('original') else 'normal']) for v in views})
        if not name.startswith('control'):trace(payload['views']['primary'],name.endswith('3'))
        scores = {v:copy.deepcopy(metric) for v in views}
        for v in views:
            gaps = {k:max(0.,(abs(metric[k])-abs(goal))/abs(goal) if k=='prosadka_pct' else (goal-metric[k])/abs(goal)) for k,goal in GOALS[s].items() if k not in ('ekspoziciya_pct','sdelok_vhodov_v_god')}
            scores[v].update(deviations=gaps,mera=max(gaps.values()))
        if bad is not None:damage(name,payload,scores,*bad)
        manifest = store.evaluate(name,s,lambda p=payload:p,scorer=lambda _,m=scores:m)
        if name.startswith('control'):result['controls'][s]=manifest
        else:result['centres'][name]=dict(attempt_id=manifest['attempt_id'],metrics=manifest['views']['primary']['metrics'],primary_screen={})
    store.finish(result)
    return store.root
