"""Pure production-shaped C105 8/14 fixture; zero strategy/history calls."""
import copy
import hashlib
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from c105_independent_synthetic import rate_markets


def tables(monkeypatch,nominal):
    from c104_independent_synthetic import monetary_payload
    from c105_book import rate_evidence
    from c105_rates import VIEW,BASE_VERSION
    t,m,_ = monetary_payload(monkeypatch,zero=True)
    for key in ('positions','dni','best5_reduced_days'):
        t[key] = pd.concat([t[key].assign(ticker=f'T{i:02}') for i in range(17)],ignore_index=True)
    t['positions']['bar'] = t['positions'].groupby('ticker').cumcount()
    full,_,original,sources = rate_markets(nominal)
    results = {}
    for name,market in [('normal',full),('original',original)]:
        work = copy.deepcopy(t)
        work['rate'] = pd.DataFrame(dict(date=market['stavka'].index,rate=market['stavka'].to_numpy()))
        view = dict(tables=work,metadata={},market=market);rate_evidence(view)
        view['metadata']['input_bar_inventory'] = {ticker:dict(rows=len(p),time_sha256=hashlib.sha256(pd.DatetimeIndex(p.vremya).asi8.astype('<i8').tobytes()).hexdigest()) for ticker,p in work['positions'].groupby('ticker')}
        for key in importlib.import_module('c105_savedmoney').TRACE:
            work.setdefault(key,pd.DataFrame())
        work['events'] = pd.DataFrame(columns=['signal_bar'])
        work['ledger'] = pd.DataFrame(columns=['bar','delta_x'])
        work['states'] = work['positions'][['ticker','bar']].assign(timestamp=pd.to_datetime(work['positions'].vremya)+pd.Timedelta(minutes=10))
        results[name] = view
    return results,m,sources


def provenance(tmp_path,sources):
    from c104_provenance import target_snapshot,selected_digest
    from c104_artifacts import file_sha
    from c105_spec import GOALS
    from c105_rates import proof
    root = Path(__file__).resolve().parents[4]
    keys = ('docs/plany/diap/kartochki/C105.md','docs/plany/diap/kartochki/C105_RATE_VIEW.md',
            'docs/plany/diap/krugi/c105_rate_actions.json','docs/plany/diap/krugi/key_rate_2014_2017_primary.csv')
    target = tmp_path/'target.csv'
    target.write_text('strategiya,pokazatel,znachenie\n'+''.join(f'{s},{k},{v}\n' for s,values in GOALS.items() for k,v in values.items()))
    hashes = {k:selected_digest(sources[k]) for k in ('rate_base_nominal','rate_adjusted_nominal','rate_base_calendar','rate_adjusted_calendar')}
    return dict(round='C105',target_csv=target_snapshot(target),preregistered_goal_values=GOALS,
        code_sha256={},contract_sha256={k:file_sha(root/k) for k in keys},
        authorization={'synthetic':True},rate_view=dict(proof(),selected_hashes=hashes),selected_sources=hashes)


def production(tmp_path,monkeypatch,nominal,bad=None):
    from c104_artifacts import RunStore
    from c104_reproduce import archive_sources
    from c105_spec import NAMES,GOALS
    prepared,metric,sources = tables(monkeypatch,nominal)
    # Rate source tables span2014–2015 while money dates are2015–2021: extend the
    # synthetic calendar to cover every persisted financial date before sealing.
    end = pd.Timestamp('2021-12-30')
    for prefix in ('base','adjusted'):
        key = 'rate_'+prefix+'_calendar';s = sources['rate_'+prefix+'_nominal']
        dates = pd.date_range('2014-01-01',end)
        sources[key] = s.reindex(s.index.union(dates)).ffill().reindex(dates)
    for label,view in prepared.items():
        source = sources['rate_base_calendar' if label=='original' else 'rate_adjusted_calendar']
        view['tables']['rate'] = pd.DataFrame(dict(date=source.index,rate=source.to_numpy()))
        view['market']['c105_rate_evidence'] = {k:sources[k] for k in ('rate_base_nominal','rate_adjusted_nominal','rate_base_calendar','rate_adjusted_calendar')}
        importlib.import_module('c105_book').rate_evidence(view)
    proof = provenance(tmp_path,sources);store = RunStore(tmp_path/'run',proof)
    archive_sources(store,proof,proof['authorization'])
    result = dict(names=NAMES,centres={},controls={})
    fixed = importlib.import_module('c104_book').VIEW_NAMES
    for name in ['control_S5','control_S6']+list(NAMES):
        strategy = name[-2:] if name.startswith('control') else name[:2]
        views = fixed if name.startswith('control') else ('primary',)
        payload = {'views':{v:copy.deepcopy(prepared['original' if v.startswith('original') else 'normal']) for v in views}}
        scores = {v:copy.deepcopy(metric) for v in views}
        for v in views:
            scores[v]['deviations'] = {k:max(0.,(abs(metric[k])-abs(goal))/abs(goal) if k=='prosadka_pct' else (goal-metric[k])/abs(goal)) for k,goal in GOALS[strategy].items() if k not in ('ekspoziciya_pct','sdelok_vhodov_v_god')}
            scores[v]['mera'] = max(scores[v]['deviations'].values())
        if bad is not None:
            damage(name,payload,scores,*bad)
        manifest = store.evaluate(name,strategy,lambda p=payload:p,scorer=lambda _,s=scores:s)
        if name.startswith('control'):
            result['controls'][strategy] = manifest
        else:
            result['centres'][name] = dict(attempt_id=manifest['attempt_id'],metrics=manifest['views']['primary']['metrics'],primary_screen={})
    store.finish(result)
    return store.root


def damage(name,payload,scores,wanted,view,kind):
    if name != wanted:
        return
    selected = payload['views'][view]
    if kind=='empty':scores[view] = {}
    elif kind=='partial':del scores[view]['sharpe_ew']
    elif kind=='states':selected['tables']['states'] = selected['tables']['states'].iloc[:-1]
    elif kind=='bar':selected['tables']['positions'].loc[1,'bar'] = 999
    elif kind=='rate':selected['tables']['rate'].loc[0,'rate'] = 999.
    elif kind=='trace':del selected['tables']['paper_nodes']
    else:raise ValueError(kind)
