"""Full C109 saved-only semantic composition. No loaders, fits or policy execution."""
import numpy as np
import pandas as pd
from c109_independent_saved_teacher import sources,verify_papers
from c109_independent_saved_models import verify_models
from c109_independent_saved_actions import verify_actions
from c109_independent_training import parameter_for
from c109_independent_features import prepare,fresh_rows

_FEATURE_CACHE={}


def verify_candidate(tables,name,*,policy_years=None,source_end=None):
    if policy_years is None:
        raise ValueError('saved policy years must be explicitly declared')
    years=sorted(set(int(y) for y in policy_years))
    if not years or min(years)<2015:
        raise ValueError('invalid declared policy years')
    _integer_schema(tables)
    frames,calendar,rates,prepared=sources(tables,source_end)
    verify_papers(tables,frames,calendar,prepared)
    _features(tables,frames,name)
    schedule=verify_models(tables,name,years)
    _requests(schedule,frames,years,name)
    verify_actions(tables,schedule,frames,prepared,name)
    return dict(status='PASS',name=name,bundle_states=len(schedule),
        head_states=sum(len(b['models']) for b in schedule),
        bundle_requests=sum(b['reason']!='not_requested' for b in schedule),
        model_requests=sum(len(b['models']) for b in schedule if b['reason']!='not_requested'),
        actual_trained_heads=sum(m is not None for b in schedule for m in b['models'].values()),
        external_market_calls=0,fit_calls=0,strategy_calls=0,historical_reruns=0)


def _integer_schema(tables):
    from c109_independent_saved_models import exact
    columns={'bar','signal_bar','entry_bar','exit_bar','deadline_days','window_start','window_end',
        'year','model_year','group','n','parameter','selected_order','age_bucket','stage',
        'feature','boundary','campaign','pending','rank'}|{'b'+str(i) for i in range(8)}
    critical=('positions','opportunities','paper_campaigns','paper_ledger','model_fits','model_selected',
              'model_trace','model_predictions','campaigns','decisions','states','ranks')
    for key in critical:
        for column in columns&set(tables[key]):
            for value in tables[key][column].dropna():
                exact(value)


def _features(tables,frames,name):
    papers=tables['paper_campaigns'].set_index('sample_id')
    opportunities=tables['opportunities'].set_index('sample_id')
    for column in ('signal_time','ticker','lower','target','deadline_days','P','A','Q0','C','W',
                   *['b'+str(i) for i in range(8)]):
        a=papers[column];b=opportunities.loc[papers.index,column]
        if not all(_same(x,y) for x,y in zip(a,b)):
            raise ValueError('paper price-policy/clock differs from known opportunity')
    keys=['x'+str(i) for i in range(8)]
    if not np.allclose(papers[keys].to_numpy(float),opportunities.loc[papers.index,keys].to_numpy(float),rtol=0,atol=0,equal_nan=True):
        raise ValueError('paper selected features differ from observable opportunity')
    _raw_features(opportunities,frames,name)


def _raw_features(opportunities,frames,name):
    import hashlib
    from pathlib import Path
    key=hashlib.sha256()
    base=Path(__file__).parent
    for path in (Path(__file__),base/'c109_independent_features.py',base/'c108_independent_features.py',base/'c103_inputs.py'):
        key.update(path.read_bytes())
    key.update((np.__version__+pd.__version__).encode())
    for ticker,frame in sorted(frames.items()):
        raw=frame.drop(columns=['position','ticker','bar'],errors='ignore')
        key.update(ticker.encode());key.update(str(list(raw.dtypes)).encode())
        key.update(pd.util.hash_pandas_object(raw,index=True).to_numpy('<u8').tobytes())
    digest=key.hexdigest()
    if digest not in _FEATURE_CACHE:
        _FEATURE_CACHE.clear()
        rows=fresh_rows(prepare(frames))
        _FEATURE_CACHE[digest]={(r['ticker'],r['signal_time']):r for r in rows}
    rows=_FEATURE_CACHE[digest]
    recovery=not name.endswith('-3')
    for row in opportunities.to_dict('records'):
        key=(row['ticker'],pd.Timestamp(row['signal_time']));expected=rows[key]
        if bool(row['ready'])!=bool(expected['ready']):
            raise ValueError('saved feature readiness differs from raw prefix')
        if not _same(row['signal_bar'],expected['signal_bar']):
            raise ValueError('saved exact noon signal bar changed')
        for field in ('P','A','Q0','C','W'):
            if not _same(row[field],expected[field]):
                raise ValueError('raw-derived level/quote or warmup None changed')
        if any(row['b'+str(i)]!=expected['b'+str(i)] for i in range(8)):
            raise ValueError('raw-derived fixed bins or undefined sentinel changed')
        if not expected['ready']:
            if any(pd.notna(row['x'+str(i)]) for i in range(8)):
                raise ValueError('undefined feature coerced to finite/bin0')
            continue
        values=[row['x'+str(i)] for i in range(8)]
        if not np.array_equal(np.array(values,float),np.array(expected['features'],float)):
            raise ValueError('saved feature formula/peer prefix corrupt')
        c,a=expected['C'],expected['levels']['A'];z=expected['levels']['P'] if name.startswith('S5') else expected['W']
        eligible=c<z if recovery else z<c<z+2*a
        lower=c-a if recovery else z-.5*a;target=z if recovery else z+2*a
        if (bool(row['eligible'])!=eligible or row['lower']!=lower or row['target']!=target
                or int(row['deadline_days'])!=(3 if recovery else 2)):
            raise ValueError('saved immutable price policy differs from known signal data')


def _same(a,b):
    return bool(pd.isna(a) and pd.isna(b)) or bool(pd.notna(a) and pd.notna(b) and a==b)


def _first(observed,cutoff):
    i=int(observed.searchsorted(cutoff))
    return observed[i] if i<len(observed) and observed[i].year==cutoff.year else pd.NaT


def _requests(schedule,frames,years,name):
    times=pd.DatetimeIndex(np.unique(np.concatenate([pd.DatetimeIndex(r.vremya).asi8 for r in frames.values()])))
    observed=times.union(times+pd.Timedelta(minutes=10))
    groups=(0,1,2) if name.endswith('-3') and not schedule[0]['ablation'] else (None,)
    for year in years:
        for group in groups:
            rows={b['fit_cutoff']:b for b in schedule if b['year']==year and b['group']==group}
            jan=pd.Timestamp(year,1,1);july=pd.Timestamp(year,7,1)
            first=_first(observed,jan);bundle=rows[jan]
            if pd.isna(first):
                if bundle['reason']!='not_requested' or pd.notna(bundle['request_time']) or bundle['valid']:
                    raise ValueError('absent year invents an actual fit request')
            elif bundle['reason']=='not_requested' or bundle['request_time']!=first:
                raise ValueError('January request not bound to first observed callback')
            rescue=bundle['reason']=='cold_train' and pd.notna(_first(observed,july))
            if (july in rows)!=rescue:
                raise ValueError('cold-only single July request omitted/invented')
            if rescue and rows[july]['request_time']!=_first(observed,july):
                raise ValueError('July logical cutoff moved with callback')
            for record in rows.values():
                parameter_for(name,record['parameter'])
                if record['fit_id']!=f'{name}:{record["fit_cutoff"].isoformat()}:{group}':
                    raise ValueError('human immutable fit ID changed')
