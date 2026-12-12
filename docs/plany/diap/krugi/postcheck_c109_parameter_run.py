"""Separate saved-only logical-view protocol; actual route needs explicit later GO."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from postcheck_c109_parameter_context import prepare_context,verify_context,inventory,canonical,sha
from postcheck_c109_parameter_packages import package_policy

BASE=Path(__file__).parent


def qualification(environment):
    overlay={str(p.resolve()):sha(p) for p in sorted(BASE.glob('postcheck_c109_parameter*.py'))}
    return dict(overlay_sha256=overlay,environment=environment,packages=package_policy())


def qualified_outer(proof_path,environment):
    if proof_path is None:raise PermissionError('Qualified outer generated proof required')
    proof=json.loads(Path(proof_path).read_text());before=proof.get('outer_before');after=proof.get('outer_after')
    if proof.get('status')!='PASS' or proof.get('exit_code')!=0 or proof.get('source_stable') is not True or before!=after:
        raise ValueError('Executed stable outer proof required')
    if proof.get('required_markers_present') is not True:
        raise ValueError('Old BOTH scientific and new canonical integration markers required')
    command=proof.get('executed_command',[])
    required={'tests/diap/test_c109_research.py','tests/diap/test_postcheck_c109_parameter.py'}
    if not required.issubset(command) or '-k' in command or '-m' not in command:
        raise ValueError('Proof must actually execute old63 and all new cases')
    if before['native']['environment']!=environment:raise ValueError('Outer environment differs')
    if before.get('packages')!=package_policy():raise ValueError('Approved package origins/RECORD changed')
    root=BASE.parents[3]
    maps=[before['combined_code_sha256'],before['native']['contract_sha256'],before['postcheck_contract_sha256']]
    for mapping in maps:
        for path,digest in mapping.items():
            source=(root/path).resolve()
            if not source.is_relative_to(root) or sha(source)!=digest:raise ValueError('Qualified source/fact changed')
    return sha(proof_path)


def run_postcheck(own_out,author_out,out,*,environment,generated_only=True,saved_go=None,proof_path=None):
    if not generated_only and not re.fullmatch(r'ROOT_SAVED_C109_POSTCHECK_[0-9a-f]{40}',str(saved_go)):
        raise PermissionError('Separate root saved-only postcheck GO required')
    proof_sha=None if generated_only else qualified_outer(proof_path,environment)
    out=Path(out).absolute()
    if any(out.resolve().is_relative_to(Path(p).resolve()) for p in (own_out,author_out)):
        raise ValueError('Postcheck cannot write inside original OUT')
    if out.exists():raise FileExistsError('Postcheck output is immutable')
    out.mkdir();qual=qualification(environment)
    context=prepare_context(own_out,author_out,out/'context',qual,allow_actual=not generated_only)
    context_file=out/'context.json';context_file.write_text(canonical(context))
    command=[sys.executable,'-I','-B','-S',str(Path(context['overlay'])/'postcheck_c109_parameter_worker.py'),
             str(context_file),str(out/'logical_report.json')]
    before=sha(context_file);started=time.perf_counter()
    with (out/'worker.log').open('xb') as stream:
        result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
    stable=sha(context_file)==before
    try:verify_context(context)
    except Exception:
        stable=False
        if result.returncode==0:raise
    record=dict(exit_code=result.returncode,command=command,elapsed_seconds=time.perf_counter()-started,
        source_stable=stable,context_sha256=context['context_sha256'],worker_log_sha256=sha(out/'worker.log'),
        generated_only=generated_only,saved_go=saved_go,qualified_outer_proof_sha256=proof_sha,financial_reruns=0)
    (out/'execution.json').write_text(canonical(record)+'\n')
    if result.returncode or not stable:raise RuntimeError('Readonly worker failed; immutable log retained')
    return json.loads((out/'logical_report.json').read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('independent','author','out','environment'):parser.add_argument('--'+arg,required=True)
    parser.add_argument('--saved-go');parser.add_argument('--actual-saved',action='store_true');parser.add_argument('--qualification')
    args=parser.parse_args();env=json.loads(Path(args.environment).read_text())
    report=run_postcheck(args.independent,args.author,args.out,environment=env,
        generated_only=not args.actual_saved,saved_go=args.saved_go,proof_path=args.qualification)
    print(json.dumps({k:report[k] for k in ('status','financial_reruns','fit_calls')}))


if __name__=='__main__':main()
