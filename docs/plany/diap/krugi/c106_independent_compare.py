"""Saved-only C106 matching; no source generator, loader, model or book call."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import c104_independent_book as B


def scalar(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max((scalar(x,b[k]) for k,x in a.items()),default=0.)
    assert np.isclose(a,b,rtol=0,atol=1e-10,equal_nan=True),(a,b)
    return abs(a-b) if np.isfinite(a) and np.isfinite(b) else 0.


def exact_frame(a,b,fields):
    assert len(a)==len(b)
    for key in fields:
        x,y=a[key],b[key]
        if pd.api.types.is_datetime64_any_dtype(x) or pd.api.types.is_datetime64_any_dtype(y):
            assert pd.DatetimeIndex(x).equals(pd.DatetimeIndex(y)),key
        else:assert x.fillna('__NULL__').tolist()==y.fillna('__NULL__').tolist(),key


def numeric_frame(a,b,fields):
    maximum=0.
    for key in fields:
        x,y=a[key].to_numpy(float),b[key].to_numpy(float)
        assert np.allclose(x,y,rtol=0,atol=1e-10,equal_nan=True),key
        valid=np.isfinite(x)&np.isfinite(y)
        if valid.any():maximum=max(maximum,float(np.max(abs(x[valid]-y[valid]))))
    return maximum


def source(own,author,manifest,name,tickers,prefix=''):
    tables=manifest['views']['primary']['artifacts'];maximum=0.;rows=0
    for ticker in tickers:
        folder=own/'source_cache'/name/ticker
        for key in ('events','decisions','directives','positions','campaigns','ledger'):
            a=pd.read_parquet(folder/('shadow2014_'+key+'.parquet'))
            record=tables[prefix+key];b=pd.read_parquet(author/record['path']);b=b[b.ticker==ticker].reset_index(drop=True)
            if a.empty or b.empty:assert len(a)==len(b);continue
            exact=[k for k in ('bar','timestamp','source_id','campaign_id','execution_id','signal_time','signal_date','kind','reason','executed','entry_eligible','entry_requested','positive_signal','occupied','entry_time','exit_time') if k in a and k in b]
            exact_frame(a,b,exact)
            if 'position' in a and 'position' in b:assert np.array_equal(a.position.to_numpy(),b.position.to_numpy())
            numeric=[k for k in ('position','old_position','price','x','old_x','delta_x','fee','fees','entry_price','exit_price','target','stop') if k in a and k in b]
            maximum=max(maximum,numeric_frame(a,b,numeric));rows+=len(a)
    return dict(max_abs_error=maximum,rows=rows)


def compare(own,author_run):
    result=B.verify_own(own)
    author=author_run/'selected' if (author_run/'selected').is_dir() else author_run
    assert (author/'completion.json').is_file()
    log=[json.loads(line) for line in (author/'lifecycle.jsonl').read_text().splitlines()]
    manifests={x['name']:json.loads((author/x['manifest']).read_text()) for x in log if x['status']=='SUCCESS'}
    assert set(manifests)==set(result['callbacks'])
    maximum=0.;arrays=0;trace={}
    for name,value in result['callbacks'].items():
        theirs=manifests[name]
        for view,item in value['views'].items():
            artifacts=theirs['views'][view]['artifacts'];positions=pd.read_parquet(author/artifacts['positions']['path'])
            for ticker in item['position_sha256']:
                a=np.load(own/name/view/(ticker+'_position.npy'),allow_pickle=False)
                b=positions.loc[positions.ticker==ticker,'position'].to_numpy(float)
                assert a.shape==b.shape and np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=False),(name,view,ticker)
                maximum=max(maximum,float(np.max(abs(a-b))) if len(a) else 0.);arrays+=1
            maximum=max(maximum,scalar(item['metrics'],theirs['views'][view]['metrics']))
        if name.startswith('control'):continue
        assert result['primary'][name]['conditions']==json.loads((author/'result.json').read_text())['centres'][name]['primary_screen']['conditions']
        tickers=list(value['views']['primary']['position_sha256'])
        if not name.endswith('3'):
            trace[name]=source(own,author,theirs,name,tickers,'shadow_')
        else:
            trace[name]={f'expert{e}':source(own,author,theirs,name[:2]+f'-{e}',tickers,f'expert{e}_') for e in (1,2)}
            artifacts=theirs['views']['primary']['artifacts']
            a=pd.read_parquet(own/name/'global_alpha.parquet');b=pd.read_parquet(author/artifacts['global_alpha']['path'])
            exact_frame(a,b,['day','cutoff','n1','n2','selected1','selected2'])
            maximum=max(maximum,numeric_frame(a,b,['G1','G2','a0','a1','a2']))
            mask=pd.read_parquet(author/artifacts['masks']['path'])
            ledger=pd.read_parquet(author/artifacts['ledger']['path'])
            decisions=pd.read_parquet(author/artifacts['decisions']['path'])
            for ticker in tickers:
                a=pd.read_parquet(own/name/ticker/'masks.parquet');b=mask[mask.ticker==ticker].reset_index(drop=True)
                exact_frame(a,b,['bar','participant1','participant2','blocked_day'])
                a=pd.read_parquet(own/name/ticker/'ledger.parquet');b=ledger[ledger.ticker==ticker].reset_index(drop=True)
                if len(a):exact_frame(a,b,['bar','timestamp','campaign_id','reason'])
                else:assert b.empty
                a=pd.read_parquet(own/name/ticker/'intents.parquet');b=decisions[decisions.ticker==ticker].reset_index(drop=True)
                if len(a):exact_frame(a,b,['timestamp','expert','campaign_id','admission_intent'])
                else:assert b.empty
    return dict(status='PASS',arrays=arrays,max_abs_error=maximum,trace=trace,
        scope='independent full14views/6metrics/years/AUX/W5; source IDs/shadow dual traces/alpha/masks/fills; separate exact SHA and tolerant float comparison')
