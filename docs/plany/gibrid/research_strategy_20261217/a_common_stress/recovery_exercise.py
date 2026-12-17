"""ONE root-authorized technical retry of the SAME frozen synthetic stress plan."""
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time
from .exercise import fixture,canonical

HERE=Path(__file__).parent
ORIGINAL='5f5f60b0e4e9dd79303b9a269af7cbb0a24ca9a8cb52477a86a3f650a8a413e8'


def worker(plan,output):
    from models_v2.gl3v.gibrid.dynamic_joint_a.gradient_data import prepare
    from models_v2.gl3v.gibrid.dynamic_joint_a.adjoint_optimizer import solve
    values=fixture(plan);batches=[(t,[(i,'POSITIVE',float(v)) for i,v in enumerate(row)]) for t,row in enumerate(values)]
    data=prepare(batches,plan['names']);start=time.perf_counter()
    result=solve(data,plan['domain_start'],plan['cut'],plan['tau_test_only'],plan['options_test_only'])
    payload=dict(status='COMPLETED_SYNTHETIC_TECHNICAL_RETRY',elapsed_seconds=time.perf_counter()-start,
        fixture_sha256=sha256(values.astype('<f8').tobytes()).hexdigest(),result=canonical(result),
        original_failed_result_sha256=ORIGINAL,technical_backend_delta_only=True,
        full_branch_exercised=result.get('full') is not None,
        full_lower_past_J=(result.get('full') is not None and result['full'].get('J') is not None
            and result['full']['J']<result['diagonal']['J']),source_reads=0,
        historical_trial_counter_changed=False,global_minimum_claimed=False)
    with Path(output).open('x') as stream:json.dump(payload,stream,indent=2,allow_nan=False);stream.write('\n')


def run(independent_result):
    path=Path(independent_result);proof=json.loads(path.read_text())
    if sha256(path.read_bytes()).hexdigest()!='4faab075f34cc217a49c0a88d62cd0d97a0c2106540e493ff17cbff36b90258c':
        raise ValueError('EXACT_INDEPENDENT_ADJOINT_PROOF_REQUIRED')
    if not proof['passed']:raise ValueError('INDEPENDENT_ADJOINT_PASS_REQUIRED')
    for relative,expected in proof['files'].items():
        if sha256((HERE.parents[4]/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError('REVIEWED_BYTES_CHANGED:'+relative)
    intent=json.loads((HERE/'output/RUN_INTENT.json').read_text());planbytes=(HERE/'PLAN.json').read_bytes()
    if sha256(planbytes).hexdigest()!=intent['plan_sha256']:raise ValueError('SAME_FROZEN_PLAN_REQUIRED')
    if sha256((HERE/'output/RESULT.json').read_bytes()).hexdigest()!=ORIGINAL:raise ValueError('ORIGINAL_FAILURE_CHANGED')
    plan=json.loads(planbytes);out=HERE/'output_adjoint1'
    if out.exists():raise ValueError('PRESERVE_ONE_TECHNICAL_RETRY')
    out.mkdir();(out/'RUN_INTENT.json').write_text(json.dumps(dict(plan_sha256=intent['plan_sha256'],
        original_failed_result_sha256=ORIGINAL,independent_result_sha256=sha256(path.read_bytes()).hexdigest(),
        backend='INNOVATION_ADJOINT_S_ONLY',same_seed_tau_options_wall_budget=True),indent=2)+'\n')
    process=mp.get_context('spawn').Process(target=worker,args=(plan,str(out/'RESULT.json')))
    start=time.monotonic();process.start()
    while process.is_alive() and time.monotonic()-start<plan['wall_budget_seconds']:process.join(timeout=1.)
    if process.is_alive():
        process.terminate();process.join();status=dict(status='WALL_BUDGET_STOP',wall_budget_seconds=plan['wall_budget_seconds'])
    else:status=dict(status='WORKER_EXIT',exitcode=process.exitcode)
    (out/'TERMINAL.json').write_text(json.dumps(status,indent=2)+'\n');print(status,flush=True)
    if (out/'RESULT.json').exists():
        payload=json.loads((out/'RESULT.json').read_text());result=payload['result']
        print(dict(seconds=payload['elapsed_seconds'],status=result['status'],selected=result.get('selected'),
            full_branch=payload['full_branch_exercised'],full_lower=payload['full_lower_past_J'],
            diagonal=result['diagonal']['status'],diagonal_J=result['diagonal'].get('J'),
            full=result['full']['status'] if result.get('full') else 'NOT_RUN',
            full_J=result['full'].get('J') if result.get('full') else None),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--independent-result',required=True);a=p.parse_args();run(a.independent_result)
