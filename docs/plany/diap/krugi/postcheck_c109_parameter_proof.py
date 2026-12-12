"""Outer proof executes unchanged old63 AND all new sparse/adapter cases once."""
import argparse
import json
import os
from pathlib import Path
import resource
import platform
import subprocess
import sys
import time
from c109_independent_proof import bindings as native_bindings,ROOT,BASE
from postcheck_c109_parameter_context import sha,canonical
from postcheck_c109_parameter_packages import package_policy

TESTS=('tests/diap/test_c109_research.py','tests/diap/test_postcheck_c109_parameter.py')
ADDED_FACTS=('docs/plany/diap/zadaniya/C109_PARAMETER_POSTCHECK_20261211.md',
    'docs/plany/diap/zadaniya/C109_POSTCHECK_IMPLEMENTATION_20261211.md',
    'docs/plany/diap/krugi/postcheck_c109_parameter_review.md',
    'docs/plany/diap/krugi/postcheck_c109_parameter_design.md')


def bindings():
    native=native_bindings()
    if len(native['code_sha256'])!=140 or len(native['contract_sha256'])!=12:
        raise ValueError('Native current140/12 qualification changed')
    overlay={str(p.relative_to(ROOT)):sha(p) for p in sorted(BASE.glob('postcheck_c109_parameter*.py'))}
    overlay[TESTS[1]]=sha(ROOT/TESTS[1])
    if set(overlay)&set(native['code_sha256']):raise ValueError('Overlay shadows native qualification')
    facts={p:sha(ROOT/p) for p in ADDED_FACTS}
    return dict(native=native,overlay_sha256=overlay,postcheck_contract_sha256=facts,
        packages=package_policy(),
        combined_code_sha256=dict(native['code_sha256'],**overlay))


def produce(out):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError('Outer proof output is immutable')
    before=bindings();out.mkdir();(out/'before.json').write_text(canonical(before)+'\n')
    command=[sys.executable,'-m','pytest',*TESTS,'-q','-s','--durations=0','--basetemp',str(out/'fixtures')]
    env=dict(os.environ,POSTCHECK_C109_GENERATED_EVIDENCE_ROOT=str(out/'fixtures'))
    started=time.perf_counter()
    with (out/'pytest.log').open('xb') as stream:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        stream.flush();os.fsync(stream.fileno())
    after=bindings();elapsed=time.perf_counter()-started
    log=(out/'pytest.log').read_text()
    required=('C109_GENERATED_POSITIVE[independent]','C109_GENERATED_POSITIVE[author]',
        'C109_GENERATED_COLD_JULY[independent]','C109_GENERATED_COLD_JULY[author]',
        'POSTCHECK_C109_GENERATED_RICH_CANONICAL=')
    complete=all(marker in log for marker in required)
    native=before['native']
    report=dict(native,status='PASS' if result.returncode==0 and before==after and complete else 'FAIL',
        exit_code=result.returncode,source_stable=before==after,executed_command=command,
        outer_before=before,outer_after=after,elapsed_seconds=elapsed,
        log_sha256=sha(out/'pytest.log'),maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        maxrss_platform=platform.system(),required_markers_present=complete,
        scope='old63 plus sparse/adapter generated matrix; no actual saved/R permission',
        actual_financial_reruns=0)
    (out/'proof.json').write_text(canonical(report)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True)
    result=produce(parser.parse_args().out)
    print(json.dumps({k:result[k] for k in ('status','exit_code','source_stable','elapsed_seconds')}))
    raise SystemExit(0 if result['status']=='PASS' else 1)


if __name__=='__main__':main()
