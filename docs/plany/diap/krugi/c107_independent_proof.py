"""Run synthetic contracts against frozen sources and write an immutable proof."""
import argparse
import ast
import json
import platform
from pathlib import Path
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from c104_artifacts import durable_json, file_sha
from c107_provenance import combined_sources, contracts

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def environment():
    import numpy as np
    import pandas as pd
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                pyarrow=version('pyarrow'), numba=version('numba'))


def bindings():
    sources = set(combined_sources()) | {Path(__file__).resolve()}
    return dict(code_sha256={str(path.relative_to(ROOT)): file_sha(path) for path in sorted(sources)},
                contract_sha256={str(path.relative_to(ROOT)): file_sha(path) for path in contracts()},
                card_sha256=file_sha(ROOT/'docs/plany/diap/kartochki/C107.md'),
                environment=environment())


def structural_check():
    paths = list(BASE.glob('c107_*.py'))+[ROOT/'tests/diap/test_c107_research.py']
    for path in paths:
        text = path.read_text()
        if len(text.splitlines()) > 500:
            raise ValueError('new C107 file exceeds500lines: '+str(path))
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno-node.lineno+1 > 60:
                raise ValueError('new C107 function exceeds60lines: '+str(path)+':'+node.name)
    return dict(files=len(paths), maximum_file_lines=max(len(path.read_text().splitlines()) for path in paths),
                rule='new C107 files<=500, functions<=60; immutable inherited helpers excluded')


def generate(out):
    path = Path(out)
    if path.exists():
        raise FileExistsError('refuse replacing immutable synthetic proof')
    before = bindings()
    structure = structural_check()
    command = [sys.executable, '-m', 'pytest', 'tests/diap/test_c107_research.py', '-q']
    print('C107 frozen-source synthetic CHECK starting; no actual market RUN', flush=True)
    started = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.monotonic()-started
    after = bindings()
    frozen = before == after
    status = 'PASS' if result.returncode == 0 and frozen else 'FAIL'
    proof = dict(before, status=status, historical_reruns=0, scope='synthetic-only, no actual C107 markets/fit',
        source_stable_during_check=frozen, structural=structure,
        check=dict(command=command, returncode=result.returncode, stdout=result.stdout,
                   stderr=result.stderr, elapsed_seconds=elapsed),
        engineering=dict(fake_max_train_rows=36000, fixed_stages=32, fixed_depth=2,
            independent_histogram_vs_scalar='covered by actual contract test',
            child_maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            maxrss_units='bytes on macOS, KiB on Linux', runtime_claim='synthetic measurements only'),
        shared_boundaries=['c103 normalize/standard_days', 'c105 bounded ETL/units/rates',
                           'canonical legacy controls I/P/ST', 'immutable RunStore/source digests'],
        independent=['features/pool/teacher/annual selection/fit/actions/execution/book/metrics/saved checker'])
    path.parent.mkdir(parents=True, exist_ok=True)
    durable_json(path, proof)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, file=sys.stderr, end='')
    print(json.dumps(dict(status=status, proof=str(path), source_stable=frozen), sort_keys=True))
    return 0 if status == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    raise SystemExit(generate(args.out))


if __name__ == '__main__':
    main()
