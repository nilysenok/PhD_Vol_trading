"""Frozen S5/1734 R_ONLY launcher. Real R requires separate parent authority.

No V implementation, permission issuer, lock writer or git mutation exists.
Importing this entrypoint never imports numerical or engine packages.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from s5_1734_frozen_contract import BASE_HASH,ENGINE_SHA,ENGINE_CLOSURE_SHA,EXPECTED,REV
from s5_1734_frozen_prepare import ROOT,BASE,package_imports,validate_packages
from s5_1734_r_artifacts import (durable_json,evaluate,sha_json,sha_file,
    verify_artifacts,EquivalenceError)

IDS = ('base',*[f'{i:02d}' for i in range(1,22)])
TICKERS = ['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS',
    'NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']
WINDOWS = dict(R=['2015-01-01','2021-12-31'],R1=['2015-01-01','2018-12-31'],
    R2=['2019-01-01','2021-12-31'])
KEYS = {'schema','stage','role','run_id','canonical_root','canonical_branch','revision',
    'engine_sha256','closure_sha256','descriptor_sha256','descriptors','size','K',
    'permitted_rezhim','tf','end','windows','tickers','routes','out','ledger',
    'packages','cache_context','goal_sha256','source_sha256','baseline'}
SOURCE_NAMES = ('s5_1734_r_only.py','s5_1734_r_io.py','s5_1734_r_runtime.py',
    's5_1734_r_collector.py','s5_1734_r_artifacts.py',
    's5_1734_frozen_prepare.py','s5_1734_frozen_contract.py')


def source_hashes():
    return {str((BASE/name).relative_to(ROOT)):sha_file(BASE/name) for name in SOURCE_NAMES}


def fixed_descriptors():
    path = ROOT/'data/run/diap_s5_1734_frozen_prepare_03/descriptors.json'
    expected = '28d03aa01673a08253df9544cbc26efe3637c27eaf26c4ed54b28b4cb12fca1e'
    if sha_file(path)!=expected:
        raise ValueError('Original frozen descriptors changed')
    payload = json.loads(path.read_text())
    result = [dict(id='base',hash=BASE_HASH,opisanie=payload['base'])]
    result += [dict(id=name,hash=item['hash'],opisanie=item['opisanie'])
        for name,item in zip(IDS[1:],payload['neighbours'])]
    return result


def validate_config(config):
    if set(config)!=KEYS:
        raise ValueError('Unknown/missing config field; no V fields are accepted')
    exact = dict(schema=1,stage='R_ONLY',canonical_root=str(ROOT),canonical_branch='gl3-v-diap',
        revision=REV,engine_sha256=ENGINE_SHA,closure_sha256=ENGINE_CLOSURE_SHA,
        size=.74,K=20,permitted_rezhim='razrabotka',tf='M10',end='2021-12-30',
        windows=WINDOWS,tickers=TICKERS)
    if any(config[key]!=value for key,value in exact.items()):
        raise PermissionError('Fixed R_ONLY mode/date/source contract changed')
    if config['role']!='author' or not config['run_id']:
        raise ValueError('This native-reference CLI is author-only; independent runner is separate')
    descriptors = config['descriptors']
    if descriptors!=fixed_descriptors() or config['descriptor_sha256']!=sha_json(descriptors):
        raise ValueError('Frozen base+21 complete descriptors changed')
    if config['source_sha256']!=source_hashes():
        raise ValueError('Code closure differs from approved source bundle')
    if config['goal_sha256']!=sha_file(ROOT/'docs/plany/diap/celi_chestnyj.csv'):
        raise ValueError('Exact goal CSV changed')
    validate_packages(config['packages'])
    out = Path(config['out'])
    if not out.is_absolute() or out.resolve().parent!=ROOT/'data/run' or not out.name.startswith('diap_s5_1734_R_'):
        raise ValueError('Production output must be a new named directory in canonical data/run')
    ledger = ROOT/'docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_S5.csv'
    if Path(config['ledger'])!=ledger:
        raise ValueError('R attempt CSV outside its explicit allowlist')
    route_names = {*(f'M10_{t}' for t in TICKERS),'imoex','stavka','stavka_cbr','dividendy','goals'}
    if set(config['routes'])!=route_names:
        raise ValueError('Exact explicit22 source routes required')
    validate_route_names(config)
    required = {f'{w}_{k}' for w in WINDOWS for k in ('sharpe_ew','sharpe_ew_252',
        'dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct','ekspoziciya_pct',
        'sdelok_vhodov_v_god','n_dnej','vhodov')}|{'R_mera'}
    if set(config['baseline'])!=required:
        raise ValueError('Historical R-only baseline field set changed')
    return config


def relative_inputs():
    values = {f'M10_{t}':f'moex_discovery/data/final_v6/candles_10m/stocks/{t}.parquet' for t in TICKERS}
    return dict(values,imoex='moex_discovery/data/final_v6/candles_10m/external/IMOEX.parquet',
        stavka='docs/plany/diap/stavka_klyuchevaya.csv',
        stavka_cbr='moex_discovery/data/external/macro/raw/key_rate_cbr.parquet',
        dividendy='docs/plany/diap/dividendy_kontr.csv',goals='docs/plany/diap/celi_chestnyj.csv')


def validate_route_names(config):
    runtime = Path(config['out'])/'runtime'
    for key,relative in relative_inputs().items():
        route = config['routes'][key]
        if set(route)!={'alias','target','identity'} or set(route['identity'])!={'dev','ino','size','mtime_ns'}:
            raise ValueError('Route shape changed')
        expected_alias = ROOT/relative if key=='goals' else runtime/relative
        if Path(route['alias'])!=expected_alias or Path(route['target'])!=(ROOT/relative).resolve():
            raise ValueError('Noncanonical path route')


def authorize(config,approval,expected_sha,approval_commit):
    """External SHA+commit are supplied by parent, never inferred from config."""
    validate_config(config)
    path = Path(approval).resolve()
    relative = path.relative_to(ROOT).as_posix()
    if not relative.startswith('docs/plany/diap/') or len(expected_sha)!=64:
        raise PermissionError('Parent approval must be an explicit canonical artifact')
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected_sha:
        raise PermissionError('External parent-approval SHA does not match')
    committed = subprocess.check_output(['git','show',f'{approval_commit}:{relative}'],cwd=ROOT)
    if content!=committed:
        raise PermissionError('Parent authority is not exactly committed')
    subprocess.run(['git','merge-base','--is-ancestor',approval_commit,'HEAD'],cwd=ROOT,check=True)
    payload = json.loads(content)
    expected = dict(schema=1,issuer='parent',stage='R_ONLY',run_id=config['run_id'],
        config_sha256=sha_json(config),allowed_ids=list(IDS),source_sha256=source_hashes())
    if payload!=expected:
        raise PermissionError('Parent approval scope/config/source differs')
    top = subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=ROOT,text=True).strip()
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if Path(top).resolve()!=ROOT or branch!='gl3-v-diap':
        raise PermissionError('Canonical worktree/branch identity changed')
    return dict(path=str(path),sha256=expected_sha,commit=approval_commit,scope='R_ONLY')


def check_baseline(values,baseline,native):
    for window in ('R','R1','R2'):
        for key in native.RE.POKAZ9:
            name = f'{window}_{key}'
            if not native.RE.ravny(baseline[name],native.RE.fmt(name,values[window][key])):
                raise EquivalenceError(f'{name}:expected{baseline[name]!r},observed{values[window][key]!r}')
    if not native.RE.ravny(baseline['R_mera'],native.RE.fmt('R_mera',values['R_mera'])):
        raise EquivalenceError('R_mera differs from historical baseline')


def run_schedule(config,market,native,out,ledger,baseline):
    from s5_1734_r_collector import collect,metrics,irao_carry,feature_trace
    from s5_1734_r_runtime import audit_imports
    from s5_1734_r_io import validate_genuine_paths
    out = Path(out)
    if (out/'outcomes.jsonl').exists() or (out/'result.json').exists():
        raise ValueError('No automatic resume or output overwrite')
    descriptors = config['descriptors']
    if [d['id'] for d in descriptors]!=list(IDS):
        raise ValueError('Exactly22 ordered callbacks required')
    records,not_run = {},[]
    def calculate(descriptor):
        audit_imports(native.runtime_root,native.runtime_snapshot)
        validate_genuine_paths(config,native)
        result = collect(market,descriptor['opisanie'],native)
        result['irao_direct_trace'] = irao_carry(market,result)
        return result
    for index,descriptor in enumerate(descriptors):
        name = descriptor['id']
        callback = lambda d=descriptor:calculate(d)
        check = (lambda values:check_baseline(values,baseline,native)) if name=='base' else None
        record = evaluate(name,callback,lambda r:metrics(market,r,native),out,ledger,
            config['run_id'],baseline_check=check)
        records[name] = record
        if record['event']=='INTERRUPTED' or name=='base' and record['event']!='SUCCESS':
            not_run = [d['id'] for d in descriptors[index+1:]]
            break
    if not not_run:
        durable_json(out/'pure_feature_trace.json',feature_trace(market,descriptors,native))
    result = dict(stage='R_ONLY',run_id=config['run_id'],records=records,not_run=not_run,
        actual_calls=len(records),new_hypotheses=0,V_permission=False)
    durable_json(out/'result.json',result)
    return result


def validate_request(request,approved_config,authority):
    from s5_1734_r_runtime import context_defaults,cache_files
    if set(request)!={'config','authority','snapshot','cache'}:
        raise ValueError('Unknown/missing worker request binding')
    if request['config']!=approved_config or request['authority']!=authority:
        raise PermissionError('Worker config/authority differs from approved saved data')
    cache = request['cache']
    if set(cache)!={'cache','phase','context','numba_env','initial_files'}:
        raise ValueError('Worker cache shape changed')
    path = (Path(approved_config['out'])/'cache/numba').resolve()
    context = dict(context_defaults(),**approved_config['cache_context'])
    expected_env = dict(NUMBA_CACHE_DIR=str(path),NUMBA_DISABLE_JIT='0')
    if cache['cache']!=str(path) or cache['phase']!='R_ONLY' or cache['context']!=context:
        raise PermissionError('Worker cache path/phase/context changed')
    if cache['numba_env']!=expected_env or cache['initial_files']!={} or cache_files(path)!={}:
        raise PermissionError('First R worker must use its exact fresh empty cache')
    return request


def materialize_inputs(config):
    """Only called after external parent authority, never by validation/import."""
    from s5_1734_r_io import read_consistent
    for key,route in config['routes'].items():
        if key=='goals':
            continue
        alias = Path(route['alias'])
        alias.parent.mkdir(parents=True,exist_ok=True)
        alias.symlink_to(route['target'])
    goal = config['routes']['goals']
    data,_ = read_consistent(goal,lambda f:f.read())
    if hashlib.sha256(data).hexdigest()!=config['goal_sha256']:
        raise ValueError('Goal CSV changed before runtime copy')
    target = Path(config['out'])/'runtime/docs/plany/diap/celi_chestnyj.csv'
    with target.open('xb') as stream:
        stream.write(data)


def phase_failure(out,phase,error):
    """Only called for an authorized, exclusively owned/claimed output."""
    outcomes = Path(out)/'outcomes.jsonl'
    count,parse_error = 0,None
    if outcomes.exists():
        for line in outcomes.read_text().splitlines():
            try:
                count += int(json.loads(line)['event']=='START')
            except (ValueError,KeyError) as problem:
                parse_error = repr(problem)
                break
    payload = dict(event='PHASE_FAILURE',phase=phase,error=repr(error),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        traceback=traceback.format_exc(),actual_calls=count if parse_error is None else None,
        valid_START_prefix=count,outcome_parse_error=parse_error,financial_START_added=False)
    durable_json(Path(out)/f'{phase}_failure.json',payload)


def claim_worker(out,request,run_id):
    out = Path(out)
    forbidden = ('result.json','outcomes.jsonl','inputs.json','worker_failure.json',
        'worker_claim.json','worker_finished.json','launch_finished.json','launch_failure.json')
    if any((out/name).exists() for name in forbidden):
        raise ValueError('Existing/started/completed worker output cannot be resumed')
    durable_json(out/'worker_claim.json',dict(run_id=run_id,pid=os.getpid(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        request_sha256=sha_json(request),scope='R_ONLY',financial_START_added=False))


def launch(config_path,approval,expected_sha,approval_commit):
    from s5_1734_r_runtime import prepare_source,configure_numba
    config = validate_config(json.loads(Path(config_path).read_text()))
    authority = authorize(config,approval,expected_sha,approval_commit)
    out = Path(config['out'])
    out.mkdir(exist_ok=False)
    # Existing-out and failed-authority exceptions occur BEFORE this owned scope.
    try:
        snapshot = prepare_source(out/'runtime')
        durable_json(out/'config.json',config)
        durable_json(out/'authority.json',authority)
        materialize_inputs(config)
        cache = configure_numba(out/'cache/numba','R_ONLY',context=config['cache_context'])
        request = dict(config=config,authority=authority,snapshot=snapshot,
            cache={k:v for k,v in cache.items() if k!='env'})
        durable_json(out/'worker_request.json',request)
        command = [sys.executable,'-I','-B',str(Path(__file__).resolve()),
            '--worker',str(out/'worker_request.json'),'--approval-sha',expected_sha,
            '--approval-commit',approval_commit,'--approval',str(Path(approval).resolve())]
        log_path = out/'worker.log'
        with log_path.open('xb') as log:
            code = subprocess.run(command,cwd=out,env=cache['env'],stdout=log,
                stderr=subprocess.STDOUT,check=False).returncode
        durable_json(out/'launch_finished.json',dict(child_returncode=code,worker_log=str(log_path)))
        print(f'R_ONLY child exit{code}; evidence:{out}; log:{log_path}')
        return code
    except BaseException as error:
        phase_failure(out,'launch',error)
        raise


def worker(request_path,approval,expected_sha,approval_commit):
    from s5_1734_r_runtime import bootstrap,cache_manifest,audit_imports
    from s5_1734_r_io import load_market
    request = json.loads(Path(request_path).read_text())
    config = validate_config(request['config'])
    authority = authorize(config,approval,expected_sha,approval_commit)
    out = Path(config['out'])
    saved = validate_config(json.loads((out/'config.json').read_text()))
    validate_request(request,saved,authority)
    claim_worker(out,request,config['run_id'])
    try:
        native = bootstrap(out/'runtime',request['snapshot'],config['packages'],request['cache'])
        market,inputs = load_market(config,native)
        durable_json(out/'inputs.json',inputs)
        result = run_schedule(config,market,native,out,config['ledger'],config['baseline'])
        durable_json(out/'cache_manifest.json',cache_manifest(request['cache'],native,inputs['market_sha256']))
        durable_json(out/'final_imports.json',audit_imports(out/'runtime',request['snapshot']))
        verify_artifacts(out)
        code = 0 if all(r['event']=='SUCCESS' for r in result['records'].values()) and len(result['records'])==22 else 1
        durable_json(out/'worker_finished.json',dict(returncode=code,actual_calls=len(result['records'])))
        return code
    except BaseException as error:
        phase_failure(out,'worker',error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--validate-config',type=Path)
    action.add_argument('--verify-artifacts',type=Path)
    action.add_argument('--run',type=Path)
    action.add_argument('--worker',type=Path)
    parser.add_argument('--approval',type=Path)
    parser.add_argument('--approval-sha')
    parser.add_argument('--approval-commit')
    args = parser.parse_args()
    if args.validate_config:
        validate_config(json.loads(args.validate_config.read_text()))
        print('R_ONLY CONFIG PASS; no authority or historical computation')
        return 0
    if args.verify_artifacts:
        print(json.dumps(verify_artifacts(args.verify_artifacts),sort_keys=True))
        return 0
    if not all((args.approval,args.approval_sha,args.approval_commit)):
        parser.error('Separate parent SHA+commit authority required; real R not authorized by codeleaf')
    return worker(args.worker,args.approval,args.approval_sha,args.approval_commit) if args.worker else launch(
        args.run,args.approval,args.approval_sha,args.approval_commit)


if __name__=='__main__':
    raise SystemExit(main())
