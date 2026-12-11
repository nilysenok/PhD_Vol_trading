"""Own callback export and saved-only verification/comparison."""
import json
import math
from pathlib import Path

import s5_1734_r_artifacts as A
from s5_1734_r_independent_contract import IDS

ROOT_MEMBERS=('config.json','authority.json','worker_request.json','inputs.json',
    'cache_manifest.json','final_imports.json','result.json','selected/manifest.json')


def seal_evidence(out):
    out=Path(out).resolve();config=read_json(out/'config.json')
    value=dict(schema=1,stage='R_ONLY',role='independent',run_id=config['run_id'],
        config_sha256=A.sha_json(config),artifacts={name:A.sha_file(out/name) for name in ROOT_MEMBERS})
    A.durable_json(out/'root_evidence.json',value)
    return value


def verify_root(out):
    config=read_json(out/'config.json');validate_saved_config(config,out)
    seal=read_json(out/'root_evidence.json')
    if set(seal)!={'schema','stage','role','run_id','config_sha256','artifacts'}:
        raise ValueError('Root evidence schema changed')
    fixed=dict(schema=1,stage='R_ONLY',role='independent',run_id=config['run_id'],config_sha256=A.sha_json(config))
    if any(seal[k]!=v for k,v in fixed.items()) or set(seal['artifacts'])!=set(ROOT_MEMBERS):
        raise ValueError('Root evidence config/source inventory changed')
    for name in ROOT_MEMBERS:
        path=out/name
        if path.is_symlink() or not path.is_file() or A.sha_file(path)!=seal['artifacts'][name]:
            raise ValueError('Immutable root artifact changed:'+name)
    request=read_json(out/'worker_request.json');authority=read_json(out/'authority.json')
    if request['config']!=config or request['authority']!=authority:
        raise ValueError('Saved config/request/authority crossbinding changed')
    if authority.get('scope')!='R_ONLY' or authority.get('role')!='independent':
        raise ValueError('Saved authority stage/role changed')
    verify_runtime(out,request['snapshot'],config)
    return config


def validate_saved_config(config,out):
    import s5_1734_r_independent_contract as C
    if set(config)!=C.A.KEYS:
        raise ValueError('Saved config exact schema changed')
    exact=dict(schema=1,stage='R_ONLY',role='independent',revision=C.A.REV,
        canonical_root=str(C.ROOT),canonical_branch='gl3-v-diap',size=.74,K=20,
        permitted_rezhim='razrabotka',tf='M10',end='2021-12-30',
        engine_sha256=C.A.ENGINE_SHA,closure_sha256=C.A.ENGINE_CLOSURE_SHA,
        windows=C.A.WINDOWS,tickers=C.A.TICKERS,out=str(out))
    if any(config[k]!=v for k,v in exact.items()):
        raise ValueError('Saved fixed R-only scope changed')
    names={str((C.BASE/n).relative_to(C.ROOT)) for n in C.NEW_NAMES+C.REF_NAMES+C.A.SOURCE_NAMES}
    if set(config['source_sha256'])!=names or any(not C.hexadecimal(v) for v in config['source_sha256'].values()):
        raise ValueError('Saved full16 source identity changed')
    if config['descriptor_sha256']!=A.sha_json(config['descriptors']):
        raise ValueError('Saved descriptor digest changed')
    expected=C.ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_independent_S5.csv'
    if config['ledger']!=str(expected):
        raise ValueError('Saved independent ledger identity changed')


def verify_runtime(out,snapshot,config):
    from s5_1734_r_runtime import cache_files
    if (snapshot['revision']!=config['revision'] or snapshot['engine_sha256']!=config['engine_sha256']
        or snapshot['engine_closure_sha256']!=config['closure_sha256']
        or snapshot['engine_count']!=31 or snapshot['engine_closure_count']!=32
        or snapshot['full_closure_count']!=35 or len(snapshot['files'])!=35
        or snapshot['full_closure_sha256']!=A.sha_json(snapshot['files'])):
        raise ValueError('Saved runtime35 identity changed')
    folder=out/'runtime/scripts/diap'
    for name,meta in snapshot['files'].items():
        path=saved_member(folder,name)
        if A.sha_file(path)!=meta['sha256']:
            raise ValueError('Saved frozen runtime source changed')
    extras=[p for p in folder.iterdir() if p.name not in snapshot['files']]
    if any(p.name!='__pycache__' or p.is_symlink() or not p.is_dir() or any(p.iterdir()) for p in extras):
        raise ValueError('Unexpected saved runtime source/cache member')
    cache=read_json(out/'cache_manifest.json')
    if cache['phase']!='R_ONLY' or cache['synthetic'] is not False or cache['cache']!=str(out/'cache/numba'):
        raise ValueError('Saved R cache identity changed')
    if cache_files(out/'cache/numba')!=cache['files']:
        raise ValueError('Saved compiled cache inventory changed')


def callback(bundle,descriptor,native):
    import numpy as np
    import pandas as pd
    import s5_1734_r_only_independent as O
    import s5_1734_r_only_money as M
    market=bundle['market'];dividends=bundle['dividends']
    result=O.evaluate_synthetic_or_selected(market,descriptor['opisanie'],bundle['index_bars'],
        native.V.normalizovat,dividends)
    ledgers=[]
    for ticker,positions in result['positions'].items():
        bars=M.attach_dividends(market['bary'][ticker],dividends[dividends.ticker==ticker])
        ledgers.append(M.book(bars,positions,ticker)['bars'])
    result['bar_ledger']=pd.concat(ledgers,ignore_index=True)
    result['timestamps']={t:np.asarray(market['bary'][t].vremya,dtype='datetime64[ns]') for t in market['bumagi']}
    result['relative_timestamps']=np.asarray(market['setka'],dtype='datetime64[ns]')
    result['position_sha256']=A.digest(result['positions'])
    result['descriptor']=descriptor
    result['selected_input_bindings']=bundle['selected_refs']
    result['input_proof_sha256']=A.sha_json(bundle['input_proof'])
    return result


def summarize(bundle,result):
    import s5_1734_r_only_metrics as Q
    values=Q.summarize(bundle['market'],result,bundle['goals']['S5'])
    values['position_sha256']=result.get('position_sha256',A.digest(result['positions']))
    return values


def evaluate(name,callback,metric_fn,out,ledger,run_id,baseline_check=None):
    return A.evaluate(name,callback,metric_fn,out,ledger,run_id,baseline_check,'independent')


def read_json(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.resolve()!=path.absolute():
        raise ValueError(f'Missing/linked saved JSON:{path}')
    return json.loads(path.read_text())


def saved_member(folder,relative):
    path=folder/relative
    if (not isinstance(relative,str) or Path(relative).name!=relative or path.is_symlink()
        or not path.is_file() or path.resolve()!=path.absolute()):
        raise ValueError('Missing/foreign saved case artifact')
    return path


def verify_inputs(out):
    import pandas as pd
    from s5_1734_r_independent_inputs import selected_schema
    from s5_1734_r_independent_contract import parse_goals
    inputs=read_json(out/'inputs.json');manifest=read_json(out/'selected/manifest.json')
    if inputs!=manifest:
        raise ValueError('Selected inputs manifest binding changed')
    from s5_1734_r_independent_contract import A as Contract,hexadecimal
    expected={*(f'M10_{t}' for t in Contract.TICKERS),'index_days','index_bars','dividends','rate','goals'}
    if set(inputs)!={'selected_refs','input_proof'} or set(inputs['selected_refs'])!=expected:
        raise ValueError('Exact full22 selected input reference set required')
    proof=inputs['input_proof']
    if set(proof)!={'inputs','selected_sha256','market_sha256'} or not hexadecimal(proof['market_sha256']):
        raise ValueError('Selected input proof schema/market digest changed')
    refs=inputs['selected_refs'];paths=[]
    if proof['selected_sha256']!={k:refs[k]['selected_sha256'] for k in refs if k!='goals'}:
        raise ValueError('Selected input table/proof digest binding changed')
    for key,ref in refs.items():
        relative=Path(ref['path']);path=out/relative
        if (relative.is_absolute() or len(relative.parts)!=2 or relative.parts[0]!='selected'
            or path.is_symlink() or not path.is_file() or path.resolve()!=path.absolute()
            or A.sha_file(path)!=ref['sha256']):
            raise ValueError(f'Selected immutable reference changed:{key}')
        if key=='goals':
            if parse_goals(path.read_bytes())!=ref['values']:
                raise ValueError('Saved exact goal values changed')
        else:
            value=pd.read_parquet(path);schema=ref['schema']
            if schema['type']=='Series':
                if list(value.columns)!=['__series_value__']:
                    raise ValueError('Saved Series container changed')
                value=value.iloc[:,0].rename(schema['name'])
            if selected_schema(value)!=schema or A.digest(value)!=ref['selected_sha256']:
                raise ValueError('Saved selected schema/index/value digest changed')
        paths.append(path.name)
    actual=list((out/'selected').iterdir())
    if any(p.is_symlink() or not p.is_file() for p in actual) or {p.name for p in actual}!={*paths,'manifest.json'}:
        raise ValueError('Selected exact inventory changed')
    return inputs


def verify_payload(folder,payload,config,descriptor,inputs):
    required={'positions','dni','sdelki','reconciliation','children','relative_trace','irao_direct_trace',
        'bar_ledger','timestamps','relative_timestamps','position_sha256','descriptor','selected_input_bindings',
        'input_proof_sha256','raw_potential_sob','raw_sob_status'}
    if set(payload)!=required or payload['descriptor']!=descriptor:
        raise ValueError('Own complete callback payload/description changed')
    if payload['selected_input_bindings']!=inputs['selected_refs'] or payload['input_proof_sha256']!=A.sha_json(inputs['input_proof']):
        raise ValueError('Own callback/input crossbinding changed')
    names=set(config['tickers'])
    if (set(payload['positions'])!=names or set(payload['timestamps'])!=names
        or set(payload['relative_trace'])!=names or len(payload['children'])!=20):
        raise ValueError('Own17 positions/timestamps/20children incomplete')
    if payload['raw_potential_sob'] is not None or payload['raw_sob_status']!='unavailable_public_API':
        raise ValueError('Native raw Sob must remain unavailable')
    for child in payload['children']:
        if set(child)!={'description','answer'}:
            raise ValueError('Own child description/answer missing')
        answer=child['answer']
        if set(answer)!={'positions','core_positions','codes','events','admission'}:
            raise ValueError('Own child evidence incomplete')
        if any(set(answer[k])!=names for k in ('positions','core_positions','codes','events')):
            raise ValueError('Own child ticker evidence incomplete')
        for key in ('positions','core_positions','codes'):
            for value in answer[key].values():require_artifact(value,'array')
        for event in answer['events'].values():
            if set(event)!={'raw','entry','level','features'}:
                raise ValueError('Own raw/entry/level/features evidence incomplete')
            for key in ('raw','entry','level'):require_artifact(event[key],'array')
            require_artifact(event['features'],'dataframe')
    for key in ('positions','timestamps'):
        for value in payload[key].values():require_artifact(value,'array')
    for key in ('dni','sdelki','bar_ledger'):require_artifact(payload[key],'dataframe')
    require_artifact(payload['relative_timestamps'],'array')
    verify_arrays(folder,payload)
    validate_references(folder,payload)


def require_artifact(value,kind):
    if not isinstance(value,dict) or set(value)!={'artifact','type'} or value['type']!=kind:
        raise ValueError(f'Required {kind} artifact reference omitted')


def load_array(folder,reference):
    import numpy as np
    require_artifact(reference,'array')
    value=np.load(saved_member(folder,reference['artifact']),allow_pickle=False,mmap_mode='r')
    if value.ndim!=1:
        raise ValueError('Own per-bar array must be one-dimensional')
    return value


def verify_arrays(folder,payload):
    import numpy as np
    import pyarrow.parquet as pq
    positions={}
    for ticker,reference in payload['positions'].items():
        value=load_array(folder,reference);times=load_array(folder,payload['timestamps'][ticker])
        if (len(times)==0 or len(value)!=len(times) or times.dtype.kind!='M'
            or np.isnat(times).any() or np.any(times[1:]<=times[:-1])
            or value.dtype!=np.dtype('float64') or not np.isfinite(value).all()
            or np.any(value<0) or np.any(value>.74+1e-12)):
            raise ValueError('Own aggregate array/timestamp/position-unit mismatch')
        positions[ticker]=value
        for child in payload['children']:
            answer=child['answer']
            for key in ('positions','core_positions','codes'):
                child_value=load_array(folder,answer[key][ticker])
                if len(child_value)!=len(times):
                    raise ValueError('Own child per-bar array length mismatch')
                if key!='codes' and (child_value.dtype!=np.dtype('float64')
                    or not np.isfinite(child_value).all() or np.any(child_value<0) or np.any(child_value>1)):
                    raise ValueError('Own child position/core must be finite unit0..1')
            event=answer['events'][ticker]
            if any(len(load_array(folder,event[k]))!=len(times) for k in ('raw','entry','level')):
                raise ValueError('Own raw/entry/level event array length mismatch')
            feature=saved_member(folder,event['features']['artifact'])
            if pq.ParquetFile(feature).metadata.num_rows!=len(times):
                raise ValueError('Own feature table timestamp length mismatch')
    if A.digest(positions)!=payload['position_sha256']:
        raise ValueError('Own published f8 position SHA differs from decoded arrays')
    grid=load_array(folder,payload['relative_timestamps'])
    if len(grid)==0 or grid.dtype.kind!='M' or np.isnat(grid).any() or np.any(grid[1:]<=grid[:-1]):
        raise ValueError('Own relative timestamp grid malformed')
    for trace in payload['relative_trace'].values():
        if set(trace)!={'index','observed_other_count'}:
            raise ValueError('Own relative trace evidence incomplete')
        for key in ('index','observed_other_count'):
            if len(load_array(folder,trace[key]))!=len(grid):
                raise ValueError('Own relative trace/grid length mismatch')


def validate_references(folder,value):
    if isinstance(value,dict):
        if 'artifact' in value:
            if set(value)!={'artifact','type'} or value['type'] not in ('array','dataframe'):
                raise ValueError('Unknown saved artifact type')
            saved_member(folder,value['artifact'])
        else:
            for item in value.values():validate_references(folder,item)
    elif isinstance(value,list):
        for item in value:validate_references(folder,item)


def verify(out):
    out=Path(out).resolve();config=verify_root(out)
    summary=A.verify_artifacts(out);result=read_json(out/'result.json')
    if config['stage']!='R_ONLY' or config['role']!='independent' or result.get('role')!='independent':
        raise ValueError('Saved independent role/stage changed')
    if result['run_id']!=config['run_id'] or result.get('config_sha256')!=A.sha_json(config):
        raise ValueError('Saved independent config/run binding changed')
    inputs=verify_inputs(out)
    if result.get('inputs_sha256')!=A.sha_json(inputs):
        raise ValueError('Saved input manifest hash changed')
    descriptors={d['id']:d for d in config['descriptors']}
    if list(descriptors)!=list(IDS):
        raise ValueError('Saved fixed22 descriptions changed')
    expected={*(p.split('/')[0] for p in ROOT_MEMBERS),'runtime','cache','selected',
        'root_evidence.json','outcomes.jsonl',*result['records']}
    lifecycle={'worker.log','worker_claim.json','worker_finished.json','launch_finished.json',
        'worker_failure.json','launch_failure.json'}
    if any(p.is_symlink() or p.name not in expected|lifecycle for p in out.iterdir()):
        raise ValueError('Unapproved root output member')
    for name,record in result['records'].items():
        if record['event']=='SUCCESS':
            verify_payload(out/name,read_json(out/name/'payload.json'),config,descriptors[name],inputs)
    return dict(summary,role='independent',selected_inputs='PASS')


def load_payload(folder,value):
    import numpy as np
    import pandas as pd
    if isinstance(value,dict):
        if 'artifact' in value:
            path=saved_member(folder,value['artifact'])
            if value['type']=='array':return np.load(path,allow_pickle=False)
            if value['type']=='dataframe':return pd.read_parquet(path)
            raise ValueError('Unknown saved type')
        return {k:load_payload(folder,v) for k,v in value.items()}
    if isinstance(value,list):return [load_payload(folder,v) for v in value]
    return value


def equal(actual,expected,label):
    import numpy as np
    import pandas as pd
    if isinstance(actual,(pd.DataFrame,pd.Series)):
        if isinstance(actual,pd.DataFrame):
            if list(actual.columns)!=list(expected.columns) or actual.shape!=expected.shape:
                raise ValueError(f'Saved frame shape/columns mismatch:{label}')
            for k in actual:equal(actual[k].to_numpy(),expected[k].to_numpy(),label+'/'+str(k))
        else:equal(actual.to_numpy(),expected.to_numpy(),label)
    elif isinstance(actual,np.ndarray):
        other=np.asarray(expected)
        if actual.shape!=other.shape:raise ValueError(f'Saved array shape mismatch:{label}')
        if actual.dtype.kind in 'fiu':ok=np.allclose(actual,other,rtol=0,atol=1e-11,equal_nan=True)
        elif actual.dtype.kind in 'Mm':ok=bool(np.all((actual==other)|(np.isnat(actual)&np.isnat(other))))
        else:ok=np.array_equal(actual,other)
        if not ok:raise ValueError(f'Saved array values mismatch:{label}')
    elif isinstance(actual,dict):
        if set(actual)!=set(expected):raise ValueError(f'Saved mapping keys mismatch:{label}')
        for k in actual:equal(actual[k],expected[k],label+'/'+str(k))
    elif isinstance(actual,(int,float)) and isinstance(expected,(int,float)):
        if not (math.isnan(actual) and math.isnan(expected)) and not math.isclose(actual,expected,rel_tol=0,abs_tol=1e-9):
            raise ValueError(f'Saved numeric mismatch:{label}')
    elif actual!=expected:
        raise ValueError(f'Saved value mismatch:{label}')


def compare_metrics(own,author):
    for window in ('R','R1','R2','without_best5'):
        for key,value in author[window].items():equal(own[window][key],value,window+'/'+key)
    for key in ('R_mera','removed_best5','years','right_mark'):
        equal(own[key],author[key],key)


def compare_saved(own,author):
    import numpy as np
    own,author=Path(own).resolve(),Path(author).resolve();verify(own)
    authority=read_json(own/'authority.json');attestation=authority['author_pass']
    if author.resolve()!=Path(attestation['out']).resolve():
        raise PermissionError('Saved author path differs from parent attestation')
    if not (author/'result.json').is_file():
        return dict(status='DEFERRED',reason='Author saved evidence unavailable',historical_computation=False)
    if A.sha_file(author/'result.json')!=attestation['result_sha256'] or A.sha_file(author/'inputs.json')!=attestation['inputs_sha256']:
        raise PermissionError('Saved author evidence differs from parent pinned SHA')
    A.verify_artifacts(author)
    ours,theirs=read_json(own/'result.json'),read_json(author/'result.json')
    if set(ours['records'])!=set(IDS) or set(theirs['records'])!=set(IDS):
        raise ValueError('Saved comparison requires complete fixed22')
    for name in IDS:
        if ours['records'][name]['event']!='SUCCESS' or theirs['records'][name]['event']!='SUCCESS':
            raise ValueError('Saved comparison requires22 SUCCESS for both roles')
        left=load_payload(own/name,read_json(own/name/'payload.json'))
        right=load_payload(author/name,read_json(author/name/'payload.json'))
        equal(left['positions'],right['positions'],name+'/positions')
        for ticker,times in left['timestamps'].items():
            observed=right['pozicii'].loc[right['pozicii'].ticker==ticker,'vremya']
            equal(times,np.asarray(observed,dtype='datetime64[ns]'),name+'/times/'+ticker)
        for i,child in enumerate(left['children']):
            equal(child['answer']['positions'],right['children'][i]['positions'],name+f'/child{i}')
        columns=['ticker','den','net','eksp','vhody','oborot','komissiya']
        a=left['dni'].sort_values(['ticker','den']).reset_index(drop=True)[columns]
        b=right['dni'].sort_values(['ticker','den']).reset_index(drop=True)[columns]
        equal(a,b,name+'/dni')
        columns=['ticker','vhod','vyhod','ves','rezultat']
        a=left['sdelki'].sort_values(['vhod','ticker'],kind='stable').reset_index(drop=True)[columns]
        b=right['sdelki'].sort_values(['vhod','ticker'],kind='stable').reset_index(drop=True)[columns]
        equal(a,b,name+'/weighted_children')
        compare_metrics(ours['records'][name]['metrics'],theirs['records'][name]['metrics'])
    return dict(status='SAVED COMPARISON PASS',fixed_callbacks=22,historical_computation=False)
