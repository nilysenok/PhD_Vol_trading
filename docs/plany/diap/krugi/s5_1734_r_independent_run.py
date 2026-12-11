"""Independent fixed1734 R orchestration. No R/V permission is issued here."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import s5_1734_r_only as A
import s5_1734_r_independent_contract as C
from s5_1734_r_artifacts import durable_json,sha_json


def run_schedule(config,bundle,native,out,ledger,baseline,callback=None,metric_fn=None):
    import s5_1734_r_independent_evidence as E
    from s5_1734_r_runtime import audit_imports
    from s5_1734_r_io import validate_genuine_paths
    out=Path(out)
    if (out/'outcomes.jsonl').exists() or (out/'result.json').exists():
        raise ValueError('Independent outputs cannot be resumed/overwritten')
    descriptors=config['descriptors']
    if [d['id'] for d in descriptors]!=list(C.IDS):
        raise ValueError('Exactly22 fixed ordered descriptions required')
    callback=E.callback if callback is None else callback
    metric_fn=E.summarize if metric_fn is None else metric_fn
    records,not_run={},[]
    def calculate(descriptor):
        if C.source_hashes()!=config['source_sha256']:
            raise ValueError('Independent source closure changed during run')
        audit_imports(native.runtime_root,native.runtime_snapshot)
        validate_genuine_paths(config,native)
        return callback(bundle,descriptor,native)
    for index,descriptor in enumerate(descriptors):
        name=descriptor['id']
        check=(lambda values:A.check_baseline(values,baseline,native)) if name=='base' else None
        record=E.evaluate(name,lambda d=descriptor:calculate(d),lambda r:metric_fn(bundle,r),
            out,ledger,config['run_id'],baseline_check=check)
        records[name]=record
        if record['event']=='INTERRUPTED' or name=='base' and record['event']!='SUCCESS':
            not_run=[d['id'] for d in descriptors[index+1:]]
            break
    inputs=dict(input_proof=bundle['input_proof'],selected_refs=bundle['selected_refs'])
    result=dict(stage='R_ONLY',role='independent',run_id=config['run_id'],
        config_sha256=sha_json(config),inputs_sha256=sha_json(inputs),records=records,
        not_run=not_run,actual_calls=len(records),new_hypotheses=0,V_permission=False)
    durable_json(out/'result.json',result)
    return result


def validate_request(request,approved_config,authority):
    return A.validate_request(request,approved_config,authority)


def load_config(path):
    return C.validate_config(json.loads(Path(path).read_text()))


def authorize(config,arguments):
    return C.authorize(config,arguments['approval'],arguments['approval_sha'],
        arguments['approval_commit'],arguments['proof'],arguments['proof_sha'],arguments['proof_commit'])


def launch(config_path,approval,expected_sha,approval_commit,proof,proof_sha,proof_commit):
    from s5_1734_r_runtime import prepare_source,configure_numba
    config=load_config(config_path)
    args=dict(approval=str(Path(approval).resolve()),approval_sha=expected_sha,approval_commit=approval_commit,
        proof=str(Path(proof).resolve()),proof_sha=proof_sha,proof_commit=proof_commit)
    authority=authorize(config,args)
    out=Path(config['out']);out.mkdir(exist_ok=False)
    try:
        snapshot=prepare_source(out/'runtime')
        durable_json(out/'config.json',config);durable_json(out/'authority.json',authority)
        A.materialize_inputs(config)
        cache=configure_numba(out/'cache/numba','R_ONLY',context=config['cache_context'])
        request=dict(config=config,authority=authority,snapshot=snapshot,
            cache={k:v for k,v in cache.items() if k!='env'})
        durable_json(out/'worker_request.json',request)
        command=[sys.executable,'-I','-B',str(Path(__file__).resolve()),'--worker',str(out/'worker_request.json')]
        for key,value in args.items():command.extend(['--'+key.replace('_','-'),value])
        with (out/'worker.log').open('xb') as log:
            code=subprocess.run(command,cwd=out,env=cache['env'],stdout=log,
                stderr=subprocess.STDOUT,check=False).returncode
        durable_json(out/'launch_finished.json',dict(child_returncode=code,worker_log=str(out/'worker.log')))
        print(f'Independent R_ONLY child exit{code}; evidence:{out}')
        return code
    except BaseException as error:
        A.phase_failure(out,'launch',error)
        raise


def worker(request_path,approval,expected_sha,approval_commit,proof,proof_sha,proof_commit):
    from s5_1734_r_runtime import bootstrap,cache_manifest,audit_imports
    from s5_1734_r_independent_inputs import load_selected
    import s5_1734_r_independent_evidence as E
    request=json.loads(Path(request_path).read_text())
    config=C.validate_config(request['config'])
    authority=C.authorize(config,approval,expected_sha,approval_commit,proof,proof_sha,proof_commit)
    out=Path(config['out']);saved=load_config(out/'config.json')
    validate_request(request,saved,authority)
    A.claim_worker(out,request,config['run_id'])
    try:
        native=bootstrap(out/'runtime',request['snapshot'],config['packages'],request['cache'])
        bundle=load_selected(config,native,out)
        inputs=dict(input_proof=bundle['input_proof'],selected_refs=bundle['selected_refs'])
        durable_json(out/'inputs.json',inputs)
        result=run_schedule(config,bundle,native,out,config['ledger'],config['baseline'])
        durable_json(out/'cache_manifest.json',cache_manifest(request['cache'],native,bundle['input_proof']['market_sha256']))
        durable_json(out/'final_imports.json',audit_imports(out/'runtime',request['snapshot']))
        E.seal_evidence(out)
        E.verify(out)
        code=0 if len(result['records'])==22 and all(r['event']=='SUCCESS' for r in result['records'].values()) else 1
        durable_json(out/'worker_finished.json',dict(returncode=code,actual_calls=len(result['records'])))
        return code
    except BaseException as error:
        A.phase_failure(out,'worker',error)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    for flag in ('validate-config','check-authority','run','worker','verify-artifacts','compare-saved'):
        action.add_argument('--'+flag,type=Path)
    for flag in ('approval','approval-sha','approval-commit','proof','proof-sha','proof-commit','author'):
        parser.add_argument('--'+flag)
    args=parser.parse_args()
    if args.validate_config:
        load_config(args.validate_config);print('INDEPENDENT CONFIG PASS; no authority or historical calculation')
        return 0
    if args.verify_artifacts or args.compare_saved:
        import s5_1734_r_independent_evidence as E
        if args.compare_saved and not args.author:parser.error('--compare-saved requires --author')
        result=E.verify(args.verify_artifacts) if args.verify_artifacts else E.compare_saved(args.compare_saved,args.author)
        print(json.dumps(result,sort_keys=True));return 0
    required=('approval','approval_sha','approval_commit','proof','proof_sha','proof_commit')
    if not all(getattr(args,k) for k in required):
        parser.error('Separate external parent approval AND proof SHA/commit required; no R/V authority issued')
    values={k:getattr(args,k) for k in required}
    if args.check_authority:
        print(json.dumps(authorize(load_config(args.check_authority),values),sort_keys=True));return 0
    target=worker if args.worker else launch
    return target(args.worker or args.run,args.approval,args.approval_sha,args.approval_commit,
        args.proof,args.proof_sha,args.proof_commit)


if __name__=='__main__':
    raise SystemExit(main())
