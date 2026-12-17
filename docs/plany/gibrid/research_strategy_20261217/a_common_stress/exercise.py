"""One predeclared synthetic optimizer stress exercise; never reads source data."""
import argparse
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).parent


def canonical(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [canonical(v) for v in value]
    return value


def fixture(plan):
    rng=np.random.default_rng(plan['seed']);m=plan['names'];days=plan['civil_days'];p=plan['truth']
    loading=np.linspace(*p['lambda_linspace'],m);alpha=np.linspace(*p['alpha_linspace'],m)
    z=rng.normal();u=rng.normal(size=m)*np.sqrt(p['q_private']/(1-p['phi_private']**2))
    values=np.empty((days,m))
    for t in range(days):
        epsilon=rng.normal(size=m)*np.sqrt(p['measurement_variance'])
        values[t]=np.exp(alpha+loading*z+u-p['measurement_variance']/2+epsilon)
        z=p['phi_common']*z+np.sqrt(1-p['phi_common']**2)*rng.normal()
        u=p['phi_private']*u+np.sqrt(p['q_private'])*rng.normal(size=m)
    return values


def worker(plan,output):
    from models_v2.gl3v.gibrid.dynamic_joint_a.gradient_data import prepare
    from models_v2.gl3v.gibrid.dynamic_joint_a.optimizer import solve
    values=fixture(plan);batches=[(t,[(i,'POSITIVE',float(v)) for i,v in enumerate(row)]) for t,row in enumerate(values)]
    prepared=prepare(batches,plan['names']);start=time.perf_counter()
    result=solve(prepared,plan['domain_start'],plan['cut'],plan['tau_test_only'],plan['options_test_only'])
    payload=dict(status='COMPLETED_SYNTHETIC_EXERCISE',elapsed_seconds=time.perf_counter()-start,
        fixture_sha256=sha256(values.astype('<f8').tobytes()).hexdigest(),result=canonical(result),
        full_branch_exercised=result.get('full') is not None,
        full_lower_past_J=(result.get('full') is not None and result['full'].get('J') is not None
            and result['full']['J']<result['diagonal']['J']),
        parameter_recovery_claimed=False,global_minimum_claimed=False,source_reads=0,
        historical_trial_counter_changed=False)
    with Path(output).open('x') as f:json.dump(payload,f,indent=2,allow_nan=False);f.write('\n')


def run():
    plan=json.loads((HERE/'PLAN.json').read_text());out=HERE/'output'
    if out.exists():raise ValueError('PRESERVE_ONE_PREDECLARED_ATTEMPT')
    out.mkdir();code=Path(__file__).read_bytes()
    intent=dict(plan_sha256=sha256((HERE/'PLAN.json').read_bytes()).hexdigest(),code_sha256=sha256(code).hexdigest(),
        scope=plan['scope'],source_reads=0,historical_trial_counter_changed=False)
    (out/'RUN_INTENT.json').write_text(json.dumps(intent,indent=2)+'\n')
    process=mp.get_context('spawn').Process(target=worker,args=(plan,str(out/'RESULT.json')))
    start=time.monotonic();process.start()
    while process.is_alive() and time.monotonic()-start<plan['wall_budget_seconds']:process.join(timeout=1.)
    if process.is_alive():
        process.terminate();process.join()
        status=dict(status='WALL_BUDGET_STOP',wall_budget_seconds=plan['wall_budget_seconds'])
    else:status=dict(status='WORKER_EXIT',exitcode=process.exitcode)
    (out/'TERMINAL.json').write_text(json.dumps(status,indent=2)+'\n')
    print(status,flush=True)
    if (out/'RESULT.json').exists():
        result=json.loads((out/'RESULT.json').read_text());r=result['result']
        print(dict(elapsed_seconds=result['elapsed_seconds'],status=r['status'],
            selected=r.get('selected'),full_branch=result['full_branch_exercised'],
            full_lower=result['full_lower_past_J'],diagonal_status=r['diagonal']['status'],
            diagonal_J=r['diagonal'].get('J'),full_status=r['full']['status'] if r.get('full') else 'NOT_RUN',
            full_J=r['full'].get('J') if r.get('full') else None),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.run:run()
    else:print('Synthetic-only; --run executes ONE frozen PLAN, no defaults or retuning')
