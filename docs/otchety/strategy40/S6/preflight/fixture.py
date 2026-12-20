"""Generate isolated 1734 inputs, M10 projections and actual synthetic C118 reference runs."""
import importlib
from pathlib import Path
import numpy as np
import pandas as pd

from envelope import TEMP, SYMBOLS, ROLES, require, sha
from r_inputs import (REF, START, END, IMPORTED, ALL_KEYS, KEYS, rates, fingerprints,
                      selected_digest, selected_schema, assemble)
from c104_artifacts import durable_json
from c110_independent_fixtures import nominal
from c118_store import RunStore
from c131_generated import raw, _descriptors


def panel(kind):
    prices = []
    for ticker in SYMBOLS:
        frame = raw(ticker,kind).drop(columns=['div','zapret_div'])
        # Include a late bar and a weekend in the full view only.
        extra = frame.iloc[:2].copy()
        extra['vremya'] = pd.to_datetime(['2014-10-04 10:00','2014-10-10 20:10'])
        frame = pd.concat([frame,extra],ignore_index=True).sort_values('vremya').reset_index(drop=True)
        if ticker=='IRAO':
            active = frame.vremya>=pd.Timestamp('2015-01-20')
            frame.loc[active,['open','high','low','close']] *= 100
            frame.loc[active,'volume'] /= 100
        frame.insert(0,'ticker',ticker)
        prices.append(frame)
    return pd.concat(prices,ignore_index=True)


def reference_steps():
    steps = nominal().copy()
    steps.loc[START] = .055
    steps.loc[pd.Timestamp('2014-03-03')] = .07
    steps.loc[pd.Timestamp('2017-12-18')] = .10  # mandatory boundary, no change
    return steps.sort_index().rename_axis(None).rename(None)


def aux_values(raw):
    times = pd.DatetimeIndex(raw.vremya.unique(),name='begin')
    times = times[(times.dayofweek<5)&(times.hour<19)]
    ix = pd.Series(1500.+np.arange(len(times))*.01,index=times,name='close')
    daily = ix.groupby(ix.index.normalize()).last().rename_axis('den')
    dividends = pd.DataFrame(dict(ticker=['IRAO','IRAO','SBER'],
        last_cum=pd.to_datetime(['2014-10-03','2016-01-06','2018-01-08']),dps=[.4,40.,.15]))
    from c_dannye import _v_kalendar
    steps = reference_steps()
    steps.loc[START-pd.Timedelta(days=7)] = .055
    rate = _v_kalendar(steps,START-pd.Timedelta(days=7),END)
    return dict(index_days=daily,index_bars=ix,dividends=dividends,rate=rate)


def place(path,kind):
    require(TEMP in path.parents and path.name=='generated' and kind in ('cash','positive'),'generated path')
    path.mkdir()
    folder = path/'M10'
    folder.mkdir()
    raw = panel(kind)
    for symbol,part in raw.groupby('ticker'):
        frame = part.drop(columns='ticker').rename(columns={'vremya':'timestamp'})
        # An excluded pre-warmup row, never a post-R observation.
        early = frame.iloc[:1].copy()
        early['timestamp'] = START-pd.Timedelta(hours=1)
        pd.concat([early,frame]).to_parquet(folder/(symbol+'.parquet'),index=False)
    aux = aux_values(raw)
    root = path/'1734'
    (root/'selected').mkdir(parents=True)
    # Opaque siblings are deliberately absent. A reader of anything else must fail.
    refs = {k:dict(selected_sha256=sha(k.encode())) for k in sorted(ALL_KEYS)}
    for k,obj in aux.items():
        dest = root/'selected'/(k+'.parquet')
        tbl = obj.to_frame('__series_value__') if isinstance(obj,pd.Series) else obj
        tbl.to_parquet(dest,index=True)
        refs[k] = dict(path=str(dest.relative_to(root)),sha256=sha(dest.read_bytes()),
                       selected_sha256=selected_digest(obj),schema=selected_schema(obj))
    doc = dict(selected_refs=refs,input_proof=dict(inputs=dict(generated=True,
               rate=dict(selected_rate_sha256=refs['rate']['selected_sha256'])),market_sha256='a'*64,
               selected_sha256={k:r['selected_sha256'] for k,r in refs.items() if k!='goals'}))
    for member in ('inputs.json','selected/manifest.json'):
        durable_json(root/member,doc)
    return raw,aux


def reference(base, role, raw, aux):
    """One synthetic setup call, published separately before C131 reads its rate input."""
    require(role in ROLES and TEMP in base.parents and base.name=='generated','fixture only')
    driver = importlib.import_module('c118_'+('independent_' if role==ROLES[1] else '')+'pipeline')
    views = assemble(raw,aux,reference_steps())
    fx = fingerprints(views)
    proof = dict(**fx,role=role,round='C118',synthetic=True,control_descriptors=_descriptors(),
                 rate_view=dict(rates.proof(),selected_hashes={k:fx['selected_sources'][k] for k in KEYS}))
    store = RunStore(base/role,proof)
    manifest = store.evaluate(REF,'S6',lambda:driver.central_result(views[0],REF,years=range(2015,2022)),
                              scorer=lambda value:driver.score_result(value,'S6'))
    store.finish({REF:manifest['views']['primary']['metrics']})
    return [sha((base/role/name).read_bytes()) for name in ('provenance.json','lifecycle.jsonl')]
