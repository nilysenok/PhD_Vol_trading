"""Isolated -I -B -S bootstrap, no live project path and no .pth execution."""
import json
import os
from pathlib import Path
import sys
import time


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if len(argv)!=2:raise ValueError('Worker needs context JSON and report path')
    context=json.loads(Path(argv[0]).read_text());report=Path(argv[1])
    if report.resolve()!=Path(context['mirror']).parent.parent/'logical_report.json':
        raise ValueError('Worker report must remain in separate postcheck output')
    if report.exists():raise FileExistsError('Report is immutable')
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from postcheck_c109_parameter_context import verify_context
    from postcheck_c109_parameter_packages import initialize,module_audit
    verify_context(context)
    cache=Path(context['runtime_cache'])
    if cache!=Path(context['mirror']).parent.parent/'runtime_cache' or cache.is_symlink():
        raise ValueError('Unapproved runtime cache')
    cache.mkdir(exist_ok=True)
    os.chdir(cache)
    origins=initialize(context)
    from postcheck_c109_parameter_calls import CallTrap
    trap=CallTrap(context['mirror']);trap.install()
    from postcheck_c109_parameter_audit import audit_role
    from postcheck_c109_parameter_compare import compare_roles
    results={};timings={}
    for role in ('independent','author'):
        started=time.perf_counter();results[role]=audit_role(context,role)
        timings[role]=time.perf_counter()-started;origins.update(module_audit(context))
    started=time.perf_counter();comparison=compare_roles(context)
    timings['comparison']=time.perf_counter()-started
    origins.update(module_audit(context));verify_context(context);trap.close()
    value=dict(status='CANONICAL_CONTENT_PASS',roles=results,comparison=comparison,
        original_schema_status='UNCHANGED; original strict FAIL retained separately',
        context_sha256=context['context_sha256'],module_origins=origins,
        financial_reruns=0,fit_calls=0,external_market_calls=0,forbidden_calls=trap.calls,timings=timings)
    with report.open('x') as stream:json.dump(value,stream,sort_keys=True,allow_nan=False)
    print(json.dumps({k:value[k] for k in ('status','context_sha256','financial_reruns','fit_calls')}),flush=True)


if __name__=='__main__':main()
