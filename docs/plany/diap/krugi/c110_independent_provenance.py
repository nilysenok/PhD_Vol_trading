"""Own C110 pre-loader proof gate and selected-only input provenance."""
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from c104_provenance import provenance as common,source_closure,sha,selected_digest

ROOT=Path(__file__).resolve().parents[4]
BASE=Path(__file__).parent
FACTS=('docs/plany/diap/kartochki/C110.md','docs/plany/diap/zadaniya/C110_IMPLEMENTATION_20261211.md',
 'docs/plany/diap/celi_chestnyj.csv','docs/plany/diap/krugi/c103_unit_actions.json',
 'docs/plany/diap/kartochki/C105_RATE_VIEW.md','docs/plany/diap/krugi/c105_rate_actions.json',
 'docs/plany/diap/krugi/key_rate_2014_2017_primary.csv')


def environment():
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        pyarrow=version('pyarrow'),numba=version('numba'),llvmlite=version('llvmlite'))


def bindings():
    seeds=[BASE/'c110_independent.py',BASE/'c110_reproduce.py',BASE/'c110_independent_rich.py',BASE/'c110_independent_final_check.py']
    seeds+=sorted((ROOT/'tests/diap').glob('test_c110*.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in source_closure(seeds)}


def proof_guard(path):
    proof=json.loads(Path(path).read_text());check=proof.get('check',{})
    if proof.get('status')!='PASS' or check.get('returncode')!=0:raise ValueError('executed full synthetic PASS required')
    if not {'command','stdout','stderr','elapsed_seconds'}.issubset(check):raise ValueError('missing actual CHECK evidence')
    if proof.get('environment')!=environment():raise ValueError('synthetic numerical environment changed')
    if not set(bindings()).issubset(proof.get('code_sha256',{})):raise ValueError('BOTH complete source/test closures required')
    if not set(FACTS).issubset(proof.get('contract_sha256',{})):raise ValueError('missing governing facts')
    for section in ('code_sha256','contract_sha256'):
        for relative,digest in proof[section].items():
            source=(ROOT/relative).resolve()
            if not source.is_relative_to(ROOT) or sha(source)!=digest:raise ValueError('changed proof binding: '+relative)
    if proof.get('card_sha256')!=sha(ROOT/FACTS[0]):raise ValueError('card mismatch')
    return proof


def provenance(full,standard,original,sources,operations):
    result=common(full,standard,original,sources,operations,seeds=[BASE/'c110_independent.py'])
    for relative in FACTS:result['contract_sha256'][relative]=sha(ROOT/relative)
    fields=('vremya','open','high','low','close','volume','div','zapret_div')
    raw={t:b[[k for k in fields if k in b]] for t,b in sorted(full['bary'].items())}
    result.update(round='C110',role='independent',candidate_raw_digest=selected_digest(raw),environment=environment(),
        candidate_units='binary0/1; fixed weight1/17',source_policy='own native first-volume source before common/window',
        scientific_dependencies='own source/models/executor/book; frozen OWN107 histogram/teacher; shared bounded ETL/public E controls')
    result['rate_view']=dict(sources['rate_view_proof'],selected_hashes={key:selected_digest(sources[key])
        for key in ('rate_base_nominal','rate_adjusted_nominal','rate_base_calendar','rate_adjusted_calendar')})
    return result
