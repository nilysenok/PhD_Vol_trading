"""Independent immutable C108 artifacts/lifecycle; saved-only financial verifier."""
import hashlib
import json
import os
from pathlib import Path
import traceback
import uuid
from datetime import datetime,timezone
import pandas as pd
import numpy as np
from c108_independent_pipeline import NAMES
from c108_independent_metrics import metrics,primary
from c108_independent_book import assemble
from c108_independent_fit import bins,predict

CALLS=(*NAMES,'control_S5','control_S6')
CONTROL_VIEWS=('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),default=str)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def durable(path,value,append=False):
    with Path(path).open('a' if append else 'x') as f:
        f.write(canonical(value)+'\n');f.flush();os.fsync(f.fileno())


def save_view(folder,view,strategy):
    folder.mkdir();tables=view['tables'];artifacts={}
    for key,frame in tables.items():
        path=folder/(key+'.parquet');frame.to_parquet(path,index=False)
        artifacts[key]=dict(path=path.name,sha256=sha(path),rows=len(frame),columns=list(frame.columns))
    result=metrics(view['market'],tables,strategy)
    meta=dict(metadata=view['metadata'],tables=artifacts,metrics=result,
              symbols=list(view['market']['bumagi']))
    durable(folder/'manifest.json',meta)
    return dict(manifest=str(folder.name)+'/manifest.json',sha256=sha(folder/'manifest.json'),metrics=result)


def write_run(callbacks,out,provenance):
    if provenance.get('synthetic') is not True:
        raise PermissionError('C108 structural NO_GO: experimental synthetic inputs only')
    if set(callbacks)!=set(CALLS):
        raise ValueError('unregistered callback')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    durable(out/'provenance.json',provenance);records=[]
    for name in CALLS:
        attempt=uuid.uuid4().hex;start=dict(status='START',name=name,attempt_id=attempt,
            timestamp=datetime.now(timezone.utc).isoformat())
        durable(out/'lifecycle.jsonl',start,True);folder=out/name;folder.mkdir()
        try:
            value=callbacks[name]();expected={'primary'} if name in NAMES else set(CONTROL_VIEWS)
            if set(value['views'])!=expected:
                raise ValueError('exact candidate/control view set required')
            views={key:save_view(folder/key,view,name[:2] if name in NAMES else name[-2:])
                   for key,view in value['views'].items()}
            durable(folder/'manifest.json',dict(name=name,attempt_id=attempt,views=views))
            terminal=dict(start,status='SUCCESS',manifest=name+'/manifest.json',manifest_sha256=sha(folder/'manifest.json'))
        except BaseException as error:
            terminal=dict(start,status='INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR',
                error=repr(error),traceback=traceback.format_exc())
            durable(folder/'failure.json',terminal)
            durable(out/'lifecycle.jsonl',terminal,True)
            raise
        durable(out/'lifecycle.jsonl',terminal,True);records.append(terminal)
    durable(out/'result.json',dict(contract='C108',records=records,actual_calls=8,views=14,
        provenance_sha256=sha(out/'provenance.json')))
    return verify_run(out)


def load_view(folder):
    meta=json.loads((folder/'manifest.json').read_text());tables={}
    if {p.name for p in folder.iterdir()}!={'manifest.json',*(r['path'] for r in meta['tables'].values())}:
        raise ValueError('unregistered view artifact')
    for key,r in meta['tables'].items():
        path=folder/r['path']
        if path.is_symlink() or path.parent!=folder or sha(path)!=r['sha256']:
            raise ValueError('saved artifact checksum/path changed')
        frame=pd.read_parquet(path)
        if len(frame)!=r['rows'] or list(frame.columns)!=r['columns']:
            raise ValueError('saved table schema changed')
        tables[key]=frame
    positions=tables['positions'];symbols=meta['symbols']
    if len(symbols)!=17 or len(set(symbols))!=17:
        raise ValueError('fixed17 saved inventory required')
    frames={t:positions.loc[positions.ticker==t].sort_values('bar').reset_index(drop=True) for t in symbols}
    rate=tables['rate'];market=dict(bary=frames,bumagi=symbols,
        stavka=pd.Series(rate['rate'].to_numpy(float),index=pd.DatetimeIndex(rate['date'])))
    return dict(market=market,tables=tables,metadata=meta['metadata']),meta


def close_numbers(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(close_numbers(a[k],b[k]) for k in a)
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return bool(np.isclose(a,b,rtol=0,atol=2e-12,equal_nan=True))
    return a==b


def verify_money(view,expected,strategy,candidate=False):
    market,tables=view['market'],view['tables'];positions={}
    for ticker,raw in market['bary'].items():
        position=raw['position'].to_numpy(float)
        if len(position)==0 or not np.isfinite(position).all() or np.min(position)<0 or np.max(position)>1:
            raise ValueError('invalid saved position')
        if candidate and (not np.isin(position,[0.,1.]).all() or np.any(position[pd.to_datetime(raw.vremya)<pd.Timestamp('2015-01-01')])):
            raise ValueError('candidate binary/fresh2015 invariant violated')
        if raw['vremya'].duplicated().any() or not raw['vremya'].is_monotonic_increasing:
            raise ValueError('invalid saved timestamp order')
        if not np.array_equal(raw['bar'].to_numpy(),np.arange(len(raw))):
            raise ValueError('incomplete saved input bar inventory')
        positions[ticker]=position
    own=assemble(market,positions)
    pd.testing.assert_frame_equal(own['dni'],tables['dni'],check_dtype=False,check_exact=False,atol=2e-12,rtol=0)
    keys=['ticker','bar','timestamp','old_x','x','delta_x','fee']
    if len(own['ledger']):
        actual=tables['ledger'].sort_values(['ticker','bar']).reset_index(drop=True)
        expected_ledger=own['ledger'].sort_values(['ticker','bar']).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected_ledger[keys],actual[keys],check_dtype=False,check_exact=True)
    measured=metrics(market,tables,strategy)
    if not close_numbers(measured,expected):
        raise ValueError('saved financial metrics changed')
    return measured


def verify_models(tables):
    fits=tables.get('model_fits')
    if fits is None:
        return
    selected=tables['model_selected']
    for _,fit in fits.iterrows():
        rows=selected.loc[selected.fit_id==fit.fit_id].sort_values('selected_order')
        if len(rows)!=fit.n or rows.sample_id.duplicated().any():
            raise ValueError('model selected sample inventory changed')
        source=tables['continuation_nodes'] if fit['head']=='CONT' else tables['paper_campaigns']
        if source_ids(source,fit['head'],int(fit.year))!=rows.sample_id.tolist():
            raise ValueError('full selected source pool/order changed')
        if not fit.valid:
            continue
        model=json.loads(fit.model_json)
        if any(type(model[k]) is not int for k in ('f0','n','stages','min_leaf')):
            raise ValueError('integer model fields must not be coerced floats')
        if model['stages']!=32 or model['min_leaf']!=100 or len(model['trees'])!=32 or model['n']!=fit.n:
            raise ValueError('model architecture changed')
        verify_trace(tables['model_trace'],fit.fit_id,model['trace'])
        if not set(rows.sample_id)<=set(source.sample_id):
            raise ValueError('unknown source sample ID')
        lookup=source.set_index('sample_id')
        for _,r in rows.iterrows():
            sample=lookup.loc[r.sample_id]
            if pd.Timestamp(sample.label_end)>=pd.Timestamp(int(fit.year),1,1):
                raise ValueError('future/unclosed sample entered model')
            if int(r.target_ticks)!=int(sample['target_'+fit['head']]):
                raise ValueError('target source binding changed')
            width=12 if fit['head']=='CONT' else 10 if fit['head']=='M1' else 8
            features=[float(sample['x'+str(i)]) for i in range(width)]
            if bins([features],fit['head'])[0]!=json.loads(r.bins_json):
                raise ValueError('model feature source binding changed')
        predictions=tables['model_predictions']
        for _,p in predictions.loc[(predictions.model_year==fit.year)&(predictions['head']==fit['head'])].iterrows():
            if predict(model,[json.loads(p.bins_json)])[0]!=int(p.score_ticks):
                raise ValueError('saved forecast/model changed')


def source_ids(source,head,year):
    if source.empty:
        return []
    eligible=source.loc[source.defined.astype(bool)&(source.status=='closed')&
        (pd.to_datetime(source.signal_time)>=pd.Timestamp('2014-01-01'))&
        (pd.to_datetime(source.label_end)<pd.Timestamp(year,1,1))]
    order=['signal_time','ticker','paper_id','node_time'] if head=='CONT' else ['signal_time','ticker','centre_id']
    return eligible.sort_values(order,kind='stable').sample_id.tolist()


def verify_trace(table,fit_id,expected):
    rows=table.loc[table.fit_id==fit_id].sort_values(['stage','path'],key=lambda x:x if x.name=='stage' else x.map(lambda v:(len(v),v)))
    if len(rows)!=len(expected):
        raise ValueError('trace row inventory changed')
    fields=('sum','residual_sum','gain_numerator','gain_denominator','leaf')
    for (_,row),ref in zip(rows.iterrows(),expected):
        if (row.stage,row.path,row['count'])!=(ref['stage'],ref['path'],ref['count']):
            raise ValueError('trace membership/order changed')
        for key in fields:
            value=row.get(key)
            if key not in ref:
                if pd.notna(value):raise ValueError('unexpected trace integer')
            elif type(ref[key]) is not int or not isinstance(value,str) or value!=str(ref[key]):
                raise ValueError('trace integer publication lost precision')


def verify_run(out):
    out=Path(out)
    if out.is_symlink():
        raise ValueError('physical output required')
    result=json.loads((out/'result.json').read_text());events=[json.loads(s) for s in (out/'lifecycle.jsonl').read_text().splitlines()]
    if {p.name for p in out.iterdir()}!={'provenance.json','lifecycle.jsonl','result.json',*CALLS}:
        raise ValueError('unregistered root artifact')
    if result['contract']!='C108' or sha(out/'provenance.json')!=result['provenance_sha256']:
        raise ValueError('provenance contract/binding changed')
    if json.loads((out/'provenance.json').read_text()).get('synthetic') is not True:
        raise PermissionError('C108 structural NO_GO: experimental synthetic archive only')
    starts=[r for r in events if r['status']=='START'];ends=[r for r in events if r['status']!='START']
    if len(starts)!=8 or [r['name'] for r in starts]!=list(CALLS) or len({r['attempt_id'] for r in starts})!=8:
        raise ValueError('exact8 unique ordered START required')
    if ends!=result['records'] or len(ends)!=8 or any(r['status']!='SUCCESS' for r in ends):
        raise ValueError('incomplete terminal/result binding')
    metrics_by={};count=0
    for start,end in zip(starts,ends):
        if start['attempt_id']!=end['attempt_id'] or start['name']!=end['name']:
            raise ValueError('attempt identity mismatch')
        path=out/end['manifest']
        if path.is_symlink() or sha(path)!=end['manifest_sha256']:
            raise ValueError('callback manifest changed')
        callback=json.loads(path.read_text());name=start['name'];metrics_by[name]={}
        expected={'primary'} if name in NAMES else set(CONTROL_VIEWS)
        if set(callback['views'])!=expected:
            raise ValueError('view inventory changed')
        if {p.name for p in path.parent.iterdir()}!={'manifest.json',*expected}:
            raise ValueError('unregistered callback artifact')
        for key,ref in callback['views'].items():
            folder=path.parent/key
            if folder.is_symlink() or sha(folder/'manifest.json')!=ref['sha256']:
                raise ValueError('view manifest changed')
            view,meta=load_view(folder)
            measured=verify_money(view,meta['metrics'],name[:2] if name in NAMES else name[-2:],candidate=name in NAMES)
            if not close_numbers(ref['metrics'],measured):
                raise ValueError('callback financial binding changed')
            verify_models(view['tables']);metrics_by[name][key]=measured;count+=1
            if name in NAMES:
                from c108_independent_saved_teacher import verify_teacher
                verify_teacher(view['market'],view['tables'])
    if result['actual_calls']!=8 or result['views']!=14 or count!=14:
        raise ValueError('fixed8calls/14views changed')
    return dict(status='SAVED PASS',actual_calls=8,views=14,historical_computation=False,metrics=metrics_by,
        primary={n:primary(metrics_by[n]['primary'],metrics_by['control_'+n[:2]]['normalized_cut_fullraw'],n[:2]) for n in NAMES})
