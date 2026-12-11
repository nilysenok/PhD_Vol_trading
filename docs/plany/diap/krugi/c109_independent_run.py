"""Own C109 run/verify/compare CLI. Actual ETL is unreachable before proof+root GO."""
import argparse
import json
from pathlib import Path
import re
import signal
import pandas as pd
import c104_artifacts as artifacts
from c109_independent_proof import ROOT,BASE,FACTS,bindings,environment,sources


def _bindings(proof_path,parent_go):
    if not re.fullmatch(r'ROOT_GO_C109_[A-Za-z0-9]+',str(parent_go)):
        raise ValueError('explicit ROOT_GO_C109_<implementationCommit> required')
    proof=json.loads(Path(proof_path).read_text())
    current=bindings()
    if proof.get('status')!='PASS' or proof.get('environment')!=environment():
        raise ValueError('current complete synthetic proof/environment required')
    command=proof.get('executed_command',[])
    if (proof.get('source_stable') is not True or proof.get('exit_code')!=0
            or 'tests/diap/test_c109_research.py' not in command or '-k' in command):
        raise ValueError('executed full stable-source C109 suite proof required')
    if proof.get('card_sha256')!=current['card_sha256']:
        raise ValueError('final card changed after synthetic proof')
    if not set(current['code_sha256']).issubset(proof.get('code_sha256',{})):
        raise ValueError('proof omits used double-role/test source closure')
    if not set(FACTS).issubset(proof.get('contract_sha256',{})):
        raise ValueError('proof omits governing/fact/goal/unit/rate contract')
    for key in ('code_sha256','contract_sha256'):
        for relative,digest in proof[key].items():
            if artifacts.file_sha(artifacts.within(ROOT,relative))!=digest:
                raise ValueError('source/fact bytes changed after proof: '+relative)
    from c104_provenance import target_snapshot
    from c107_independent_metrics import TARGETS
    goals=target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv')['values']
    fields=('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')
    if any([goals[s][k] for k in fields]!=TARGETS[s] for s in TARGETS):
        raise ValueError('fixed target values differ from own metric reducer')
    return proof


def production_run(out,parent_go,synthetic_proof):
    proof=_bindings(synthetic_proof,parent_go)
    boot=artifacts.RunStore(out,dict(role='independent',contract='C109',parent_go=parent_go,
        synthetic_proof=proof,proof_sha256=artifacts.file_sha(synthetic_proof)))
    previous=signal.signal(signal.SIGTERM,_terminated)
    try:
        boot.log('ETL_START',name='bounded_selected_inputs')
        from c105_inputs import load_markets
        full,standard,original,selected_sources=load_markets()
        result=_selected_run(Path(out)/'selected',full,standard,original,selected_sources,proof,parent_go,synthetic_proof)
        boot.finish(dict(role='independent',selected='selected',result=result,
            comparison=dict(status='DEFERRED',reason='independent result preserved before author matching')))
        return result
    except BaseException as error:
        boot.log('RUN_ERROR',name='boot',exception=type(error).__name__,message=str(error));raise
    finally:
        signal.signal(signal.SIGTERM,previous)


def _terminated(number,frame):
    raise SystemExit(128+number)


def _selected_run(out,full,standard,original,selected_sources,proof,parent_go,proof_path):
    from c109_provenance import provenance
    from c104_provenance import selected_digest
    from c104_reproduce import operations as legacy_operations
    from c109_independent_pipeline import central_result,R_YEARS,NAMES
    from c109_independent_controls import control_result
    from c109_independent_stage import run_stage
    from c109_independent_archive import archive
    if len(full['bary'])!=17 or any(raw.vremya.max()>=pd.Timestamp('2021-12-31') for raw in full['bary'].values()):
        raise ValueError('R109 requires bounded fixed17 source<=2021-12-30')
    operations=legacy_operations();baseline=provenance(full,standard,original,selected_sources,operations)
    facts=dict(baseline,round='C109',role='independent',code_sha256=proof['code_sha256'],
        contract_sha256=proof['contract_sha256'],card_sha256=proof['card_sha256'],
        environment=proof['environment'],policy_years=list(R_YEARS),source_scope_end='2021-12-30')
    facts['authorization']=dict(parent_go=str(parent_go),synthetic_proof=str(proof_path),
        synthetic_proof_sha256=artifacts.file_sha(proof_path),synthetic=proof)
    rate=selected_sources['rate_view_proof']
    if rate['view_id']!='C105_CBR_EFFECTIVE_2014_V1':
        raise ValueError('corrected effective rate-view evidence required')
    facts['rate_view']=dict(rate,selected_hashes={key:selected_digest(selected_sources[key]) for key in
        ('rate_base_nominal','rate_adjusted_nominal','rate_base_calendar','rate_adjusted_calendar')})
    cache={}
    callbacks={name:lambda n=name:central_result(full,n,years=R_YEARS,cache=cache) for name in NAMES}
    callbacks.update({f'control_{s}':lambda s=s:control_result(full,standard,original,operations[s]) for s in ('S5','S6')})
    def finish():
        if provenance(full,standard,original,selected_sources,operations)!=baseline:
            raise ValueError('selected inputs/source changed during RUN')
        _bindings(proof_path,parent_go)
    from c109_registry import append_start
    def starting(name,strategy,entry):
        from c109_independent_training import parameter_for
        value='fixed size1' if name.startswith('control') else parameter_for(name)
        append_start(ROOT/f'docs/plany/diap/cel/prosmotry_c109_independent_{strategy}.csv',name,value,entry)
    return run_stage(out,callbacks,facts,archive=lambda store:archive(store,facts,facts['authorization']),
                     finish_check=finish,on_start=starting)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    run=commands.add_parser('run');run.add_argument('--out',required=True);run.add_argument('--parent-go',required=True)
    run.add_argument('--synthetic-proof',required=True)
    check=commands.add_parser('verify');check.add_argument('--out',required=True)
    compare=commands.add_parser('compare');compare.add_argument('--out',required=True);compare.add_argument('--author')
    args=parser.parse_args(argv)
    if args.command=='run':
        result=production_run(args.out,args.parent_go,args.synthetic_proof)
    elif args.command=='verify':
        from c109_independent_stage import verify
        result=verify(args.out)
    else:
        from c109_independent_compare import compare as saved_compare
        result=saved_compare(args.out,args.author)
    print(json.dumps(result,default=artifacts.serial,sort_keys=True))


if __name__=='__main__':
    main()
