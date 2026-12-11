"""Executed C109 synthetic proof producer with immutable before/after bindings."""
import importlib.metadata
import json
import platform
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import c104_artifacts as artifacts

ROOT=Path(__file__).resolve().parents[4]
BASE=Path(__file__).parent
FACTS=('docs/plany/diap/kartochki/C109.md',
    'docs/plany/diap/kartochki/C105.md','docs/plany/diap/kartochki/C106.md',
    'docs/plany/diap/kartochki/C107.md','docs/plany/diap/kartochki/C108.md',
    'docs/plany/diap/kartochki/C104.md','docs/plany/diap/celi_chestnyj.csv',
    'docs/plany/diap/krugi/c103_unit_actions.json','docs/plany/diap/kartochki/C105_RATE_VIEW.md',
    'docs/plany/diap/krugi/c105_rate_actions.json','docs/plany/diap/krugi/key_rate_2014_2017_primary.csv',
    'docs/plany/diap/zadaniya/C109_IMPLEMENTATION_20261211.md')


def environment():
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        pyarrow=importlib.metadata.version('pyarrow'),numba=importlib.metadata.version('numba'))


def sources():
    from c104_provenance import source_closure
    seeds=[BASE/'c109_independent_run.py',BASE/'c109_reproduce.py',BASE/'c109_proof.py',
           ROOT/'tests/diap/test_c109_research.py']
    if not all(p.is_file() for p in seeds):
        raise ValueError('both current CLIs/tests required before source proof')
    return source_closure(seeds,folders=[BASE,ROOT/'scripts/diap',ROOT/'tests/diap'])


def bindings():
    return dict(code_sha256={str(p.relative_to(ROOT)):artifacts.file_sha(p) for p in sources()},
        contract_sha256={p:artifacts.file_sha(ROOT/p) for p in FACTS},environment=environment(),
        card_sha256=artifacts.file_sha(ROOT/FACTS[0]))


def produce(out):
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError('proof output is immutable')
    before=bindings();out.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-m','pytest','tests/diap/test_c109_research.py','-q','-s',
             '--basetemp',str(out/'fixtures')]
    started=time.perf_counter()
    with (out/'pytest.log').open('xb') as stream:
        completed=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    elapsed=time.perf_counter()-started;after=bindings()
    result=dict(before,status='PASS' if completed.returncode==0 and before==after else 'FAIL',
        executed_command=command,exit_code=completed.returncode,elapsed_seconds=elapsed,
        source_stable=before==after,after_bindings=after,log_sha256=artifacts.file_sha(out/'pytest.log'),
        maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,maxrss_platform=platform.system(),
        scope='generated synthetic only; no actual109 markets/N/history',actual109_R=0)
    artifacts.durable_json(out/'proof.json',result)
    return result


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True)
    args=parser.parse_args(argv);result=produce(args.out)
    print(json.dumps({k:result[k] for k in ('status','exit_code','elapsed_seconds','source_stable')},sort_keys=True))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
